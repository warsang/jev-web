import { mkdirSync, existsSync, writeFileSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";

import * as ort from "onnxruntime-web";
import { AutoTokenizer, env } from "@huggingface/transformers";

const MODEL = "Lukitaduarte/dinah-1";
const REVISION = "b518a5e773597a00b13cfdae928ca1fd65c208f1";
const FILE = "onnx/model_int8.onnx";
const FIXTURES = fileURLToPath(new URL("../../test/fixtures/", import.meta.url));
const CACHE = process.env.DINAH_CACHE ?? join(tmpdir(), "dinah-1-fixtures");

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("../../node_modules/onnxruntime-web/dist/", import.meta.url).href;
env.cacheDir = CACHE;
env.useBrowserCache = false;
env.allowLocalModels = false;

function compareCodePoints(a, b) {
  const x = Array.from(a);
  const y = Array.from(b);
  for (let i = 0; i < Math.min(x.length, y.length); i++) {
    const cx = x[i].codePointAt(0);
    const cy = y[i].codePointAt(0);
    if (cx !== cy) return cx - cy;
  }
  return x.length - y.length;
}

function sortKeysDeep(value) {
  if (Array.isArray(value)) return value.map(sortKeysDeep);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(
      Object.keys(value)
        .sort(compareCodePoints)
        .map((key) => [key, sortKeysDeep(value[key])]),
    );
  }
  return value;
}

function render(content) {
  if (content === null || content === undefined) return "";
  if (typeof content === "string") return content.trim();
  return JSON.stringify(sortKeysDeep(content));
}

function hfUrl(path) {
  return `https://huggingface.co/${MODEL}/resolve/${REVISION}/${path}`;
}

async function download(path) {
  const target = join(CACHE, path.replaceAll("/", "_"));
  if (existsSync(target)) return target;
  const response = await fetch(hfUrl(path));
  if (!response.ok) throw new Error(`fetch ${path} failed (HTTP ${response.status})`);
  const data = Buffer.from(await response.arrayBuffer());
  writeFileSync(target, data);
  return target;
}

function softmax(values, temperature) {
  const scaled = values.map((value) => Number(value) / temperature);
  const max = Math.max(...scaled);
  const exps = scaled.map((value) => Math.exp(value - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((value) => value / total);
}

function temperatureAt(table, qtype, count) {
  return Number(table[qtype][Math.min(Math.max(count, 2), 9) - 2]);
}

function calibrated(confLogit, platt) {
  const z = Number(platt[0]) * Number(confLogit) + Number(platt[1]);
  return 1 / (1 + Math.exp(-Math.min(30, Math.max(-30, z))));
}

function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

const QTYPE = { noul: 0, choice: 1, score: 2 };

function normalize(defs) {
  return defs.map((q) => {
    const type = q.type;
    const instructions = String(q.instructions ?? "").trim();
    let options;
    if (type === "noul") {
      options = Array.isArray(q.options) && q.options.length ? q.options.map(String) : ["no", "yes"];
    } else {
      options = (q.options ?? []).map(String);
    }
    return { type, instructions, options };
  });
}

function optionContents(question) {
  if (question.type === "noul") {
    return ["The statement above is false.", question.instructions];
  }
  return question.options;
}

function layout(tokenizer, stateRendered, question, special) {
  const ids = (text) => (text === "" ? [] : Array.from(
    tokenizer(text, { add_special_tokens: false }).input_ids.data, Number));
  const instructionsRendered = render(question.instructions);
  const instructionIds = ids(instructionsRendered);
  const stateIds = ids(stateRendered);
  const contents = optionContents(question).map(render);
  const optionIds = contents.map(ids);
  const sequence = [special.cls, ...instructionIds, special.sep, ...stateIds, special.sep];
  const optPositions = [];
  optionIds.forEach((tokens) => {
    optPositions.push(sequence.length);
    sequence.push(special.opt, ...tokens);
  });
  return {
    type: question.type,
    qtype: QTYPE[question.type],
    instructionsRendered,
    optionContents: contents,
    pieces: {
      instructions: instructionIds,
      state: stateIds,
      options: optionIds,
    },
    ids: sequence,
    optPositions,
  };
}

function reshape(values, width) {
  return Array.from({ length: values.length / width }, (_, i) =>
    values.slice(i * width, (i + 1) * width));
}

function packRows(rows, padId, padMultiple) {
  const B = rows.length;
  const n = Math.max(...rows.map((row) => row.optPositions.length));
  const longest = Math.max(...rows.map((row) => row.ids.length));
  const L = Math.ceil(longest / padMultiple) * padMultiple;
  const ids = new Array(B * L).fill(padId);
  const padMask = new Array(B * L).fill(0);
  const optPositions = new Array(B * n).fill(0);
  const optMask = new Array(B * n).fill(0);
  const qtype = new Array(B).fill(0);
  rows.forEach((row, i) => {
    row.ids.forEach((id, t) => {
      ids[i * L + t] = id;
      padMask[i * L + t] = 1;
    });
    row.optPositions.forEach((position, j) => {
      optPositions[i * n + j] = position;
      optMask[i * n + j] = 1;
    });
    qtype[i] = row.qtype;
  });
  return { B, L, n, ids, padMask, optPositions, optMask, qtype, longest };
}

async function runGraph(session, batch) {
  const int64 = (data, dims) =>
    new ort.Tensor("int64", BigInt64Array.from(data, BigInt), dims);
  const bool = (data, dims) => new ort.Tensor("bool", Uint8Array.from(data), dims);
  const out = await session.run({
    ids: int64(batch.ids, [batch.B, batch.L]),
    pad_mask: bool(batch.padMask, [batch.B, batch.L]),
    opt_positions: int64(batch.optPositions, [batch.B, batch.n]),
    opt_mask: bool(batch.optMask, [batch.B, batch.n]),
    qtype: int64(batch.qtype, [batch.B]),
  });
  const logits = out.logits.data;
  const conf = out.conf_logit.data;
  const rows = Array.from({ length: batch.B }, (_, i) =>
    Array.from({ length: batch.n }, (_, j) =>
      Number(Number(logits[i * batch.n + j]).toFixed(6))));
  const confLogits = Array.from({ length: batch.B }, (_, i) =>
    Number(Number(conf[i]).toFixed(6)));
  return { logits: rows, confLogit: confLogits };
}

function buildAnswer(question, logits, confLogit, cfg) {
  const count = question.type === "noul" ? 2 : question.options.length;
  const values = logits.slice(0, count);
  const temperature = temperatureAt(cfg.temperature, QTYPE[question.type], count);
  const probabilities = softmax(values, temperature);
  const confidence = calibrated(confLogit, cfg.platt);
  const distribution = Object.fromEntries(
    question.options.map((label, i) => [label, Number(probabilities[i].toFixed(8))]));
  if (question.type === "choice") {
    const best = argmax(probabilities);
    return {
      answer: {
        type: "choice",
        choice: question.options[best],
        index: best,
        probabilities: distribution,
        confidence: Number(confidence.toFixed(8)),
      },
      probabilities: probabilities.map((p) => Number(p.toFixed(8))),
      confidence: Number(confidence.toFixed(8)),
    };
  }
  if (question.type === "noul") {
    return {
      answer: {
        type: "noul",
        noul: Number(probabilities[1].toFixed(8)),
        probabilities: distribution,
        confidence: Number(confidence.toFixed(8)),
      },
      probabilities: probabilities.map((p) => Number(p.toFixed(8))),
      confidence: Number(confidence.toFixed(8)),
    };
  }
  const best = argmax(probabilities);
  return {
    answer: {
      type: "score",
      score: Number(probabilities.reduce((total, p, i) => total + p * i, 0).toFixed(8)),
      level: best,
      probabilities: distribution,
      confidence: Number(confidence.toFixed(8)),
    },
    probabilities: probabilities.map((p) => Number(p.toFixed(8))),
    confidence: Number(confidence.toFixed(8)),
  };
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
        options: ["cosmetic", "minor", "moderate", "serious", "critical"],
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
    ],
  },
  {
    name: "overlong-refusal",
    state: "The package arrived broken. ".repeat(2000),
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
  const config = JSON.parse(readFileSync(configPath, "utf8"));
  const dinah = config.dinah;
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL, {
    revision: REVISION,
    progress_callback: () => {},
  });
  const special = {
    cls: tokenizer.convert_tokens_to_ids("[CLS]"),
    sep: tokenizer.convert_tokens_to_ids("[SEP]"),
    pad: tokenizer.convert_tokens_to_ids("[PAD]"),
    opt: tokenizer.convert_tokens_to_ids(dinah.opt_token),
  };
  if (special.cls !== config.cls_token_id
    || special.sep !== config.sep_token_id
    || special.pad !== config.pad_token_id
    || special.opt !== dinah.opt_token_id) {
    throw new Error(`tokenizer special ids disagree with config.json: ${JSON.stringify(special)}`);
  }
  const session = await ort.InferenceSession.create(readFileSync(modelPath), {
    executionProviders: ["wasm"],
  });
  const inputNames = [...session.inputNames].sort();
  const outputNames = [...session.outputNames].sort();
  if (JSON.stringify(inputNames) !== JSON.stringify(
    ["ids", "opt_mask", "opt_positions", "pad_mask", "qtype"])) {
    throw new Error(`unexpected inputs: ${JSON.stringify(session.inputNames)}`);
  }
  if (JSON.stringify(outputNames) !== JSON.stringify(["conf_logit", "logits"])) {
    throw new Error(`unexpected outputs: ${JSON.stringify(session.outputNames)}`);
  }
  const cfg = {
    maxLength: dinah.max_length,
    padMultiple: dinah.pad_multiple,
    optToken: dinah.opt_token,
    optTokenId: dinah.opt_token_id,
    temperature: dinah.calibration.temperature,
    platt: dinah.calibration.platt,
    questionTypes: dinah.question_types,
  };
  const cases = [];
  for (const definition of CASES) {
    const questions = normalize(definition.questions);
    const stateRendered = render(definition.state);
    const rows = questions.map((question) => layout(tokenizer, stateRendered, question, special));
    const requiredLength = Math.max(...rows.map((row) => row.ids.length));
    if (requiredLength > cfg.maxLength) {
      cases.push({
        name: definition.name,
        state: definition.state,
        stateRendered,
        questionDefs: definition.questions,
        requiredLength,
        expectedError: "RangeError",
      });
      continue;
    }
    const batch = packRows(rows, special.pad, cfg.padMultiple);
    const batchOutput = await runGraph(session, batch);
    const singles = [];
    for (const row of rows) {
      singles.push(await runGraph(session, packRows([row], special.pad, cfg.padMultiple)));
    }
    const fixtureQuestions = questions.map((question, i) => {
      const single = singles[i];
      const built = buildAnswer(question, single.logits[0], single.confLogit[0], cfg);
      return {
        type: question.type,
        qtype: QTYPE[question.type],
        instructionsRendered: rows[i].instructionsRendered,
        optionContents: rows[i].optionContents,
        pieces: rows[i].pieces,
        ids: rows[i].ids,
        optPositions: rows[i].optPositions,
        logits: single.logits[0].slice(0, question.type === "noul" ? 2 : question.options.length),
        confLogit: single.confLogit[0],
        probabilities: built.probabilities,
        confidence: built.confidence,
        answer: built.answer,
      };
    });
    const batchAnswers = questions.map((question, i) =>
      buildAnswer(question, batchOutput.logits[i], batchOutput.confLogit[i], cfg).answer);
    cases.push({
      name: definition.name,
      state: definition.state,
      stateRendered,
      questionDefs: definition.questions,
      questions: fixtureQuestions,
      batch: {
        L: batch.L,
        n: batch.n,
        ids: reshape(batch.ids, batch.L),
        padMask: reshape(batch.padMask, batch.L),
        optPositions: reshape(batch.optPositions, batch.n),
        optMask: reshape(batch.optMask, batch.n),
        qtype: batch.qtype,
        logits: batchOutput.logits,
        confLogit: batchOutput.confLogit,
        answers: batchAnswers,
      },
    });
    console.log("case", definition.name, "length", batch.longest, "padded", batch.L);
  }
  const fixture = {
    model: MODEL,
    revision: REVISION,
    file: FILE,
    config: cfg,
    specialTokens: special,
    cases,
  };
  const path = join(FIXTURES, "dinah-protocol.json");
  writeFileSync(path, `${JSON.stringify(fixture, null, 1)}\n`);
  console.log("wrote", path);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
