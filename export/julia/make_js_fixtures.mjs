import { mkdirSync, existsSync, writeFileSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";

import * as ort from "onnxruntime-web";
import { AutoTokenizer, env } from "@huggingface/transformers";

import {
  bufferJuliaBatch, encodeJuliaQuestions, juliaAnswersFromLogits, renderJuliaContent,
} from "../../src/julia.mjs";
import {
  JULIA_DEFAULT_FILE, JULIA_DEFAULT_MODEL, JULIA_DEFAULT_REVISION, JULIA_DEFAULTS,
} from "../../src/julia/constants.mjs";

const MODEL = JULIA_DEFAULT_MODEL;
const REVISION = JULIA_DEFAULT_REVISION;
const FILE = JULIA_DEFAULT_FILE;
const FIXTURES = fileURLToPath(new URL("../../test/fixtures/", import.meta.url));
const CACHE = process.env.JULIA_CACHE ?? join(tmpdir(), "julia-1-fixtures");
const HEAD_LENGTH = JULIA_DEFAULTS.headLength;
const MAX_LENGTH = JULIA_DEFAULTS.maxLen;

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("../../node_modules/onnxruntime-web/dist/", import.meta.url).href;
env.cacheDir = CACHE;
env.useBrowserCache = false;
env.allowLocalModels = false;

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

function pythonJSON(value) {
  if (Array.isArray(value)) return `[${value.map(pythonJSON).join(", ")}]`;
  if (value && value.constructor === Object) {
    return `{${Object.entries(value)
      .map(([key, item]) => `${JSON.stringify(key)}: ${pythonJSON(item)}`)
      .join(", ")}}`;
  }
  return JSON.stringify(value);
}

function encodeWith(tokenizer, text) {
  return Array.from(tokenizer(text, { add_special_tokens: false }).input_ids.data, Number);
}

function normalize(defs) {
  return defs.map((q) => {
    const type = q.type ?? "choice";
    const instructions = String(q.instructions ?? "");
    const provided = Array.isArray(q.options) ? q.options.map(String) : [];
    const options = type === "noul" && provided.length === 0 ? ["no", "yes"] : provided;
    return { type, instructions, options };
  });
}

function optionTexts(question) {
  if (question.type === "noul") {
    return question.options.length ? question.options : ["no", "yes"];
  }
  return question.options;
}

function serialize(tokenizer, question, stateRendered, special) {
  const marker = tokenizer.mask_token;
  const clean = (text) => String(text).replaceAll(marker, " ");
  const type = question.type;
  const headText = `${type} question: ${clean(question.instructions)}`;
  const head = encodeWith(tokenizer, headText);
  const optionLabels = optionTexts(question);
  const optionTextsHere = optionLabels.map((option) => ` ${clean(option)}`);
  const optionIds = optionTextsHere.map((text) => encodeWith(tokenizer, text));
  for (const tokens of optionIds) {
    if (tokens.length > JULIA_DEFAULTS.optionTokenLimit) {
      throw new RangeError("option exceeds 48-token model contract");
    }
  }
  const options = optionIds.map((tokens) => [special.mask, ...tokens]);
  let budget = HEAD_LENGTH - options.reduce((sum, tokens) => sum + tokens.length, 0);
  if (budget < JULIA_DEFAULTS.minHeadBudget) {
    const perOption = Math.max(
      4, Math.floor((HEAD_LENGTH - JULIA_DEFAULTS.minHeadBudget) / options.length));
    const trimmed = options.map((tokens) => tokens.slice(0, perOption));
    if (trimmed.some((tokens, i) => tokens.length !== optionIds[i].length + 1)) {
      throw new RangeError("question/options exceed lossless head budget");
    }
    budget = HEAD_LENGTH - trimmed.reduce((sum, tokens) => sum + tokens.length, 0);
    options.splice(0, options.length, ...trimmed);
  }
  if (head.length > budget) throw new RangeError("head exceeds lossless head budget");
  const ids = [special.cls, ...head, special.sep];
  const markers = [];
  for (const option of options) {
    markers.push(ids.length);
    ids.push(...option);
  }
  ids.push(special.sep);
  const stateText = clean(stateRendered);
  const stateIds = encodeWith(tokenizer, stateText);
  const room = MAX_LENGTH - ids.length - 1;
  if (room < 1) throw new RangeError("question/options exceed sequence budget");
  if (stateIds.length > room) throw new RangeError("state exceeds lossless context budget");
  ids.push(...stateIds, special.sep);
  return {
    headText,
    headIds: head,
    optionTexts: optionTextsHere,
    optionIds,
    stateText,
    stateIds,
    ids,
    markers,
    qtype: { choice: 0, score: 1, noul: 2 }[type],
  };
}

function referenceSoftmax(values) {
  const peak = Math.max(...values);
  const weights = values.map((value) => Math.exp(value - peak));
  const total = weights.reduce((sum, value) => sum + value, 0);
  return weights.map((value) => value / total);
}

function referenceDisplay(raw) {
  const winner = raw.indexOf(Math.max(...raw));
  if (raw[winner] > 0.95 && raw.every((value, i) => i === winner || value < 0.045)) {
    return raw.map((_, i) => Number(i === winner));
  }
  const visible = raw.map((value) => (value >= 0.01 ? value : 0));
  const visibleTotal = visible.reduce((sum, value) => sum + value, 0);
  return visible.map((value) => value / visibleTotal);
}

function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

function buildAnswer(question, probabilities) {
  const distribution = Object.fromEntries(
    question.options.map((label, i) => [label, Number(probabilities[i].toFixed(8))]));
  const confidence = Number(Math.max(...probabilities).toFixed(8));
  if (question.type === "choice") {
    const best = argmax(probabilities);
    return {
      type: "choice",
      choice: question.options[best],
      index: best,
      probabilities: distribution,
      confidence,
    };
  }
  if (question.type === "noul") {
    return {
      type: "noul",
      noul: Number(probabilities[1].toFixed(8)),
      probabilities: distribution,
      confidence,
    };
  }
  const best = argmax(probabilities);
  return {
    type: "score",
    score: Number(probabilities.reduce((sum, p, i) => sum + p * i, 0).toFixed(8)),
    level: best,
    probabilities: distribution,
    confidence,
  };
}

function runBatch(session, batch) {
  return session.run({
    input_ids: new ort.Tensor("int64", batch.ids, [batch.B, batch.L]),
    attention_mask: new ort.Tensor("int64", batch.attentionMask, [batch.B, batch.L]),
    marker_pos: new ort.Tensor("int64", batch.markerPos, [batch.B, batch.K]),
    marker_mask: new ort.Tensor("bool", batch.markerMask, [batch.B, batch.K]),
    qtype: new ort.Tensor("int64", batch.qtype, [batch.B]),
  });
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
        options: ["refund", "replacement"],
      },
    ],
  },
  {
    name: "two-option-choice",
    state: "The login button returns a 500 error on every attempt.",
    questions: [
      {
        type: "choice",
        instructions: "Is this a bug report?",
        options: ["no", "yes"],
      },
    ],
  },
  {
    name: "twenty-option-choice",
    state: "Route this message to the right specialty queue.",
    questions: [
      {
        type: "choice",
        instructions: "Which queue?",
        options: Array.from({ length: 20 }, (_, i) => `queue-${i + 1}`),
      },
    ],
  },
  {
    name: "twenty-one-option-refusal",
    state: "Route this message to the right specialty queue.",
    questions: [
      {
        type: "choice",
        instructions: "Which queue?",
        options: Array.from({ length: 21 }, (_, i) => `queue-${i + 1}`),
      },
    ],
  },
  {
    name: "overlong-refusal",
    state: "The package arrived broken and the courier left before I could inspect it. ".repeat(400),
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
  const modelPath = await download(FILE);
  const dataPath = await download(`${FILE}.data`);

  const tokenizer = await AutoTokenizer.from_pretrained(MODEL, {
    revision: REVISION,
    progress_callback: () => {},
  });
  const special = {
    mask: tokenizer.mask_token_id,
    cls: tokenizer.cls_token_id ?? tokenizer.bos_token_id,
    sep: tokenizer.sep_token_id,
    marker: tokenizer.mask_token,
    bos: tokenizer.bos_token_id,
    eos: tokenizer.eos_token_id,
    pad: tokenizer.pad_token_id,
  };
  if (!Number.isInteger(special.mask) || !Number.isInteger(special.cls) || !Number.isInteger(special.sep)) {
    throw new Error(`tokenizer is missing special ids: ${JSON.stringify(special)}`);
  }

  const session = await ort.InferenceSession.create(new Uint8Array(readFileSync(modelPath)), {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
    externalData: [{ path: `${FILE}.data`, data: new Uint8Array(readFileSync(dataPath)) }],
  });
  const inputNames = [...session.inputNames].sort();
  const outputNames = [...session.outputNames].sort();
  if (JSON.stringify(inputNames) !== JSON.stringify(
    ["attention_mask", "input_ids", "marker_mask", "marker_pos", "qtype"])) {
    throw new Error(`unexpected inputs: ${JSON.stringify(session.inputNames)}`);
  }
  if (JSON.stringify(outputNames) !== JSON.stringify(["logits"])) {
    throw new Error(`unexpected outputs: ${JSON.stringify(session.outputNames)}`);
  }

  const cases = [];
  for (const definition of CASES) {
    const questions = normalize(definition.questions);
    const stateRendered = typeof definition.state === "string"
      ? definition.state
      : pythonJSON(definition.state);
    if (renderJuliaContent(definition.state) !== stateRendered) {
      throw new Error(`renderJuliaContent disagrees for ${definition.name}`);
    }
    let rows;
    try {
      const encoded = encodeJuliaQuestions({
        encode: (text) => encodeWith(tokenizer, text),
        stateText: definition.state,
        questions: definition.questions,
        maxLength: MAX_LENGTH,
        headLength: HEAD_LENGTH,
        clsId: special.cls,
        sepId: special.sep,
        markerId: special.mask,
        markerToken: special.marker,
      });
      rows = encoded.rows.map((row) => ({
        headText: row.headText,
        headIds: row.headIds,
        optionTexts: row.optionTexts,
        optionIds: row.optionIds,
        stateText: row.stateText,
        stateIds: row.stateIds,
        ids: row.ids,
        markers: row.markers,
        qtype: row.qtype,
      }));
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      cases.push({
        name: definition.name,
        state: definition.state,
        stateRendered,
        questionDefs: definition.questions,
        expectedError: "RangeError",
        message: error.message,
      });
      console.log("case", definition.name, "RangeError", error.message);
      continue;
    }

    const references = questions.map((question) =>
      serialize(tokenizer, question, stateRendered, special));
    references.forEach((reference, i) => {
      if (JSON.stringify(reference.ids) !== JSON.stringify(rows[i].ids)
        || JSON.stringify(reference.markers) !== JSON.stringify(rows[i].markers)
        || reference.qtype !== rows[i].qtype) {
        throw new Error(`source layout disagrees with index.js for ${definition.name}[${i}]`);
      }
    });

    const fixtureQuestions = [];
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i];
      const batch = bufferJuliaBatch([row]);
      const output = await runBatch(session, batch);
      const data = typeof output.logits.getData === "function"
        ? await output.logits.getData()
        : output.logits.data;
      const logits = Array.from({ length: batch.K }, (_, j) =>
        Number(Number(data[j]).toFixed(8)));
      const answers = juliaAnswersFromLogits({
        logits: [logits],
        questions: [definition.questions[i]],
      });
      const raw = referenceSoftmax(logits);
      const referenceAnswer = buildAnswer(questions[i], raw);
      const display = referenceDisplay(raw);
      if (answers[0].type !== referenceAnswer.type
        || Object.keys(referenceAnswer.probabilities).some((label) =>
          Math.abs(answers[0].probabilities[label] - referenceAnswer.probabilities[label]) > 1e-6)) {
        throw new Error(`answer disagrees with reference for ${definition.name}[${i}]`);
      }
      fixtureQuestions.push({
        type: row.qtype === 0 ? "choice" : row.qtype === 1 ? "score" : "noul",
        qtype: row.qtype,
        instructionsRendered: row.headText,
        optionTexts: row.optionTexts,
        pieces: {
          head: row.headIds,
          options: row.optionIds,
          state: row.stateIds,
        },
        ids: row.ids,
        markers: row.markers,
        markerMask: row.markers.map(() => 1),
        logits,
        probabilities: referenceAnswer.probabilities,
        displayProbabilities: display.map((value) => Number(value.toFixed(8))),
        answer: referenceAnswer,
      });
    }
    cases.push({
      name: definition.name,
      state: definition.state,
      stateRendered,
      questionDefs: definition.questions,
      questions: fixtureQuestions,
    });
    console.log("case", definition.name, "length", Math.max(...rows.map((row) => row.ids.length)));
  }

  const fixture = {
    model: MODEL,
    revision: REVISION,
    file: FILE,
    config: {
      maxLength: MAX_LENGTH,
      headLength: HEAD_LENGTH,
      padMultiple: JULIA_DEFAULTS.padMultiple,
      optionTokenLimit: JULIA_DEFAULTS.optionTokenLimit,
    },
    specialTokens: special,
    cases,
  };
  const path = join(FIXTURES, "julia-protocol.json");
  writeFileSync(path, `${JSON.stringify(fixture, null, 1)}\n`);
  console.log("wrote", path);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
