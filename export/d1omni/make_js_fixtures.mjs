import { mkdirSync, existsSync, writeFileSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";

import * as ort from "onnxruntime-web";
import { AutoTokenizer, env } from "@huggingface/transformers";

const MODEL = "onnx-community/d1-omni-600M-ONNX";
const REVISION = "4ebc1b97bf1477485371c79d1cf8d5e4e8eebfa0";
const FILE = "onnx/model_q4.onnx";
const DATA_FILE = "onnx/model_q4.onnx_data";
const DATA_PATH = "model_q4.onnx_data";
const MAX_LEN = 896;
const FIXTURES = fileURLToPath(new URL("../../test/fixtures/", import.meta.url));
const CACHE = process.env.D1OMNI_CACHE ?? join(tmpdir(), "d1-omni-600m-fixtures");

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("../../node_modules/onnxruntime-web/dist/", import.meta.url).href;
env.cacheDir = CACHE;
env.useBrowserCache = false;
env.allowLocalModels = false;

const QTYPES = { choice: 0, score: 1, noul: 2 };
const DELIM = {
  state: "<|reserved_7|>",
  q: "<|reserved_8|>",
  opt: "<|reserved_9|>",
  optEnd: "<|reserved_10|>",
  decide: "<|reserved_11|>",
};
const MARKER = "<|mask|>";
const SPECIAL = /<\|([A-Za-z0-9_]+)\|>/g;

function escape(text) {
  return String(text).replace(SPECIAL, "<\u00a6$1\u00a6>");
}

function jsonSpaced(value) {
  if (value === null || value === undefined) return "null";
  if (typeof value === "string") return JSON.stringify(value);
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (Array.isArray(value)) return `[${value.map(jsonSpaced).join(", ")}]`;
  if (typeof value === "object") {
    const entries = Object.entries(value).filter(([, item]) => item !== undefined);
    return `{${entries.map(([key, item]) => `${JSON.stringify(key)}: ${jsonSpaced(item)}`).join(", ")}}`;
  }
  return JSON.stringify(String(value));
}

function serialize(state) {
  return typeof state === "string" ? state : jsonSpaced(state);
}

function criterion(value) {
  return typeof value === "string" ? value : jsonSpaced(value);
}

function noulText(value, fallback) {
  return value === null || value === undefined || value === "" ? fallback : criterion(value);
}

function renderOptions(question) {
  if (question.type === "choice") {
    const criteria = question.criteria ?? {};
    return question.options.map((label) => {
      const description = criteria[label];
      return description === null || description === undefined || description === ""
        ? label
        : `${label}: ${criterion(description)}`;
    });
  }
  if (question.type === "score") {
    return question.options.map((level, i) => `level ${i}: ${criterion(level)}`);
  }
  const criteria = question.criteria ?? {};
  return [
    `false: ${noulText(criteria.false ?? criteria.no, "no, the statement does not hold")}`,
    `true: ${noulText(criteria.true ?? criteria.yes, "yes, the statement holds")}`,
  ];
}

function hfUrl(path) {
  return `https://huggingface.co/${MODEL}/resolve/${REVISION}/${path}`;
}

async function download(path) {
  const target = join(CACHE, path.replaceAll("/", "_"));
  if (existsSync(target)) return target;
  const response = await fetch(hfUrl(path));
  if (!response.ok) throw new Error(`fetch ${path} failed (HTTP ${response.status})`);
  writeFileSync(target, Buffer.from(await response.arrayBuffer()));
  return target;
}

function softmax(values) {
  const max = Math.max(...values);
  const exps = values.map((value) => Math.exp(value - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((value) => value / total);
}

function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

const round = (value, digits = 8) => Number(Number(value).toFixed(digits));

function layout(tokenizer, state, question, special) {
  const enc = (text) => Array.from(
    tokenizer(escape(text), { add_special_tokens: false }).input_ids.data, Number);
  const optionTexts = renderOptions(question);
  const optionEncoded = [];
  const optionIds = [];
  const questionIds = [special.q, ...enc(String(question.instructions ?? ""))];
  const markers = [];
  for (const text of optionTexts) {
    const encoded = escape(` ${text}`);
    optionEncoded.push(encoded);
    const tokens = enc(encoded);
    optionIds.push(tokens);
    markers.push(questionIds.length + 1);
    questionIds.push(special.opt, special.marker, ...tokens, special.optEnd);
  }
  questionIds.push(special.decide);
  const stateEncoded = escape(serialize(state));
  const stateTokens = enc(stateEncoded);
  const stateIds = [special.state, ...stateTokens];
  const ids = [special.bos, ...stateIds, ...questionIds];
  return {
    type: question.type,
    qtype: QTYPES[question.type],
    instructions: String(question.instructions ?? ""),
    optionTexts,
    optionEncoded,
    stateEncoded,
    pieces: {
      instructions: enc(String(question.instructions ?? "")),
      state: stateTokens,
      options: optionIds,
    },
    ids,
    markers: markers.map((marker) => marker + 1 + stateIds.length),
  };
}

function packRows(rows, padId) {
  const B = rows.length;
  const L = Math.max(...rows.map((row) => row.ids.length));
  const K = Math.max(...rows.map((row) => row.markers.length));
  const inputIds = new Array(B * L).fill(padId);
  const attentionMask = new Array(B * L).fill(0);
  const markerPos = new Array(B * K).fill(0);
  const markerMask = new Array(B * K).fill(0);
  const qtype = new Array(B).fill(0);
  rows.forEach((row, i) => {
    row.ids.forEach((id, t) => {
      inputIds[i * L + t] = id;
      attentionMask[i * L + t] = 1;
    });
    row.markers.forEach((position, j) => {
      markerPos[i * K + j] = position;
      markerMask[i * K + j] = 1;
    });
    qtype[i] = row.qtype;
  });
  return { B, L, K, inputIds, attentionMask, markerPos, markerMask, qtype };
}

function reshape(values, width) {
  return Array.from({ length: values.length / width }, (_, i) =>
    values.slice(i * width, (i + 1) * width));
}

async function runGraph(session, batch) {
  const int64 = (data, dims) =>
    new ort.Tensor("int64", BigInt64Array.from(data, BigInt), dims);
  const out = await session.run({
    input_ids: int64(batch.inputIds, [batch.B, batch.L]),
    attention_mask: int64(batch.attentionMask, [batch.B, batch.L]),
    prefix_len: int64(new Array(batch.B).fill(0), [batch.B]),
    marker_pos: int64(batch.markerPos, [batch.B, batch.K]),
    marker_mask: int64(batch.markerMask, [batch.B, batch.K]),
    qtype: int64(batch.qtype, [batch.B]),
  });
  const data = out.logits.data;
  return {
    dims: Array.from(out.logits.dims),
    logits: Array.from({ length: batch.B }, (_, i) =>
      Array.from({ length: batch.K }, (_, j) => round(data[i * batch.K + j], 6))),
  };
}

function buildAnswer(question, logits) {
  const count = question.type === "noul" ? 2 : question.options.length;
  const probs = softmax(logits.slice(0, count));
  if (question.type === "choice") {
    const best = argmax(probs);
    return {
      answer: {
        type: "choice",
        choice: question.options[best],
        index: best,
        probabilities: Object.fromEntries(
          question.options.map((label, i) => [label, round(probs[i])])),
        confidence: round(Math.max(...probs)),
      },
      probabilities: probs.map((p) => round(p)),
    };
  }
  if (question.type === "noul") {
    return {
      answer: {
        type: "noul",
        noul: round(probs[1]),
        probabilities: { no: round(probs[0]), yes: round(probs[1]) },
        confidence: round(Math.max(...probs)),
      },
      probabilities: probs.map((p) => round(p)),
    };
  }
  return {
    answer: {
      type: "score",
      score: round(probs.reduce((total, p, i) => total + p * i, 0)),
      level: argmax(probs),
      legend: Object.fromEntries(question.options.map((level, i) => [String(i), level])),
      probabilities: Object.fromEntries(probs.map((p, i) => [String(i), round(p)])),
      confidence: round(Math.max(...probs)),
    },
    probabilities: probs.map((p) => round(p)),
  };
}

function normalize(defs) {
  return defs.map((q) => ({
    type: q.type,
    instructions: String(q.instructions ?? "").trim(),
    options: q.type === "noul"
      ? (Array.isArray(q.options) && q.options.length ? q.options.map(String) : ["no", "yes"])
      : (q.options ?? []).map(String),
    ...(q.criteria !== undefined ? { criteria: q.criteria } : {}),
  }));
}

const CASES = [
  {
    name: "mixed-choice-noul-score",
    state: "The customer wrote: I was charged twice for the same order, nobody answers my emails, and I want my money back before Friday.",
    questions: [
      {
        type: "choice",
        instructions: "Which team should handle this ticket?",
        options: ["billing", "technical", "sales"],
        criteria: {
          billing: "payments and refunds",
          technical: "bugs and outages",
          sales: "pricing and plans",
        },
      },
      {
        type: "noul",
        instructions: "Does this message convey urgency?",
      },
      {
        type: "score",
        instructions: "How severe is the problem?",
        options: ["cosmetic", "minor", "moderate", "critical"],
      },
    ],
  },
  {
    name: "unicode-object-state",
    state: {
      customer: "Zoë Ångström",
      note: "Ünïcode ✓ 東京 — refund please",
      order: { id: 42, refunds: [1, 2], urgent: true },
    },
    questions: [
      {
        type: "choice",
        instructions: "Which queue should receive this?",
        options: ["refund", "replacement", "escalation"],
        criteria: {
          refund: "return the money",
          replacement: "send a new unit",
          escalation: "manager review",
        },
      },
      {
        type: "noul",
        instructions: "Is the customer asking for money back?",
        criteria: {
          true: "yes, a refund is requested",
          false: "no, nothing is refunded",
        },
      },
    ],
  },
  {
    name: "overlong-refusal",
    state: "The package arrived broken. ".repeat(400),
    questions: [
      {
        type: "noul",
        instructions: "Is the package broken?",
      },
    ],
  },
];

async function main() {
  mkdirSync(CACHE, { recursive: true });
  mkdirSync(FIXTURES, { recursive: true });
  const configPath = await download("config.json");
  const modelPath = await download(FILE);
  const dataPath = await download(DATA_FILE);
  const config = JSON.parse(readFileSync(configPath, "utf8"));
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL, {
    revision: REVISION,
    progress_callback: () => {},
  });
  const special = {
    bos: tokenizer.bos_token_id,
    pad: tokenizer.pad_token_id,
    state: tokenizer.convert_tokens_to_ids(DELIM.state),
    q: tokenizer.convert_tokens_to_ids(DELIM.q),
    opt: tokenizer.convert_tokens_to_ids(DELIM.opt),
    optEnd: tokenizer.convert_tokens_to_ids(DELIM.optEnd),
    decide: tokenizer.convert_tokens_to_ids(DELIM.decide),
    marker: tokenizer.convert_tokens_to_ids(MARKER),
  };
  if (!Number.isInteger(special.bos) || !Number.isInteger(special.pad)) {
    throw new Error(`tokenizer has no bos/pad ids: ${JSON.stringify(special)}`);
  }
  const data = readFileSync(dataPath);
  const session = await ort.InferenceSession.create(readFileSync(modelPath), {
    executionProviders: ["wasm"],
    externalData: [{ path: DATA_PATH, data }],
  });
  const inputs = [...session.inputNames].sort();
  const outputs = [...session.outputNames].sort();
  if (JSON.stringify(inputs) !== JSON.stringify(
    ["attention_mask", "input_ids", "marker_mask", "marker_pos", "prefix_len", "qtype"])) {
    throw new Error(`unexpected inputs: ${JSON.stringify(inputs)}`);
  }
  if (JSON.stringify(outputs) !== JSON.stringify(["logits"])) {
    throw new Error(`unexpected outputs: ${JSON.stringify(outputs)}`);
  }
  const src = await import("../../src/d1omni/protocol.mjs");
  const srcEncode = (text) =>
    Array.from(tokenizer(text, { add_special_tokens: false }).input_ids.data, Number);
  const srcTokenId = (token) => tokenizer.convert_tokens_to_ids(token);
  const cases = [];
  for (const definition of CASES) {
    const questions = normalize(definition.questions);
    const rows = questions.map((question) =>
      layout(tokenizer, definition.state, question, special));
    const requiredLength = Math.max(...rows.map((row) => row.ids.length));
    if (requiredLength > MAX_LEN) {
      cases.push({
        name: definition.name,
        state: definition.state,
        stateRendered: serialize(definition.state),
        stateEncoded: escape(serialize(definition.state)),
        questionDefs: definition.questions,
        requiredLength,
        expectedError: "RangeError",
      });
      console.log("case", definition.name, "length", requiredLength, "refused");
      continue;
    }
    rows.forEach((row, i) => {
      const prompt = src.buildD1OmniPrompt({
        encode: srcEncode,
        tokenId: srcTokenId,
        bosId: special.bos,
        state: definition.state,
        question: questions[i],
        maxLen: MAX_LEN,
      });
      if (JSON.stringify(prompt.ids) !== JSON.stringify(row.ids)) {
        throw new Error(`src ids disagree with the reference for ${definition.name}[${i}]`);
      }
      if (JSON.stringify(prompt.markers) !== JSON.stringify(row.markers)) {
        throw new Error(`src markers disagree with the reference for ${definition.name}[${i}]`);
      }
      if (JSON.stringify(prompt.options) !== JSON.stringify(row.optionTexts)) {
        throw new Error(`src options disagree with the reference for ${definition.name}[${i}]`);
      }
    });
    const batch = packRows(rows, special.pad);
    const batchOutput = await runGraph(session, batch);
    const singles = [];
    for (const row of rows) singles.push(await runGraph(session, packRows([row], special.pad)));
    const fixtureQuestions = questions.map((question, i) => {
      const single = singles[i];
      const built = buildAnswer(question, single.logits[0]);
      return {
        type: question.type,
        qtype: QTYPES[question.type],
        instructions: rows[i].instructions,
        optionTexts: rows[i].optionTexts,
        optionEncoded: rows[i].optionEncoded,
        pieces: rows[i].pieces,
        ids: rows[i].ids,
        markers: rows[i].markers,
        logits: single.logits[0],
        probabilities: built.probabilities,
        answer: built.answer,
      };
    });
    const batchAnswers = questions.map((question, i) =>
      buildAnswer(question, batchOutput.logits[i]).answer);
    cases.push({
      name: definition.name,
      state: definition.state,
      stateRendered: serialize(definition.state),
      stateEncoded: escape(serialize(definition.state)),
      questionDefs: definition.questions,
      questions: fixtureQuestions,
      batch: {
        B: batch.B,
        L: batch.L,
        K: batch.K,
        inputIds: reshape(batch.inputIds, batch.L),
        attentionMask: reshape(batch.attentionMask, batch.L),
        markerPos: reshape(batch.markerPos, batch.K),
        markerMask: reshape(batch.markerMask, batch.K),
        qtype: batch.qtype,
        logits: batchOutput.logits,
        answers: batchAnswers,
      },
    });
    console.log("case", definition.name, "length", batch.L, "markers", batch.K,
      "dims", batchOutput.dims.join(","));
  }
  const fixture = {
    model: MODEL,
    revision: REVISION,
    file: FILE,
    license: "LFM Open License v1.0",
    licenseSource: "https://huggingface.co/LiquidAI/d1-omni-600M/blob/main/LICENSE",
    config: {
      maxLength: config.max_length,
      imageTextLength: config.image_text_length,
      audioTextLength: config.audio_text_length,
      maxLen: MAX_LEN,
    },
    specialTokens: special,
    graph: { inputs, outputs },
    cases,
  };
  const path = join(FIXTURES, "d1omni-protocol.json");
  writeFileSync(path, `${JSON.stringify(fixture, null, 1)}\n`);
  console.log("wrote", path);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
