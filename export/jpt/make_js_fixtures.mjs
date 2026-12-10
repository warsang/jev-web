import { createWriteStream, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";

delete globalThis.Float16Array;

const ort = await import("onnxruntime-node");
const { AutoTokenizer, env } = await import("@huggingface/transformers");

import { normalizeQuestions } from "../../src/questions.mjs";
import {
  JPT_DEFAULT_FILE, JPT_DEFAULT_MODEL, JPT_DEFAULT_REVISION,
  JPT_MAX_LEN, JPT_TEMPERATURE, buildJptPrompt, jptAnswersFromLogits, jptStateInputs,
} from "../../src/jpt.mjs";

const MODEL = JPT_DEFAULT_MODEL;
const REVISION = JPT_DEFAULT_REVISION;
const FILE = JPT_DEFAULT_FILE;
const MAX_LEN = JPT_MAX_LEN;
const TEMPERATURE = JPT_TEMPERATURE;
const SHARDS = ["model.onnx.data_000", "model.onnx.data_001", "model.onnx.data_002"];
const TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "config.json"];
const CACHE = process.env.JPT_CACHE ?? join(tmpdir(), "jpt-4b-onnx-fixtures");
const FIXTURES = fileURLToPath(new URL("../../test/fixtures/", import.meta.url));

env.allowLocalModels = true;
env.allowRemoteModels = false;
env.useBrowserCache = false;

const hfUrl = (path) => `https://huggingface.co/${MODEL}/resolve/${REVISION}/${path}`;

async function download(path) {
  const target = join(CACHE, path);
  if (existsSync(target) && readFileSize(target) > 0) return target;
  const response = await fetch(hfUrl(path));
  if (!response.ok || !response.body) {
    throw new Error(`fetch ${path} failed (HTTP ${response.status})`);
  }
  await pipeline(Readable.fromWeb(response.body), createWriteStream(target));
  console.log("downloaded", path, readFileSize(target));
  return target;
}

function readFileSize(path) {
  return statSync(path).size;
}

function float16(bits) {
  const sign = (bits & 0x8000) ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : NaN;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

async function tensorRow(tensor, row) {
  const data = tensor.data;
  const width = tensor.dims[tensor.dims.length - 1];
  const start = row * width;
  return { width, at: (index) => (tensor.type === "float16" && data instanceof Uint16Array
    ? float16(data[start + index])
    : Number(data[start + index])) };
}

function metadataList(metadata) {
  if (Array.isArray(metadata)) {
    return metadata.map((meta) => ({
      name: meta.name,
      type: meta.type ?? null,
      shape: Array.from(meta.shape ?? meta.dims ?? []),
    }));
  }
  return Object.entries(metadata).map(([name, meta]) => ({
    name,
    type: meta.type ?? null,
    shape: Array.from(meta.shape ?? meta.dims ?? []),
  }));
}

function reshape(values, width) {
  return Array.from({ length: values.length / width }, (_, i) =>
    values.slice(i * width, (i + 1) * width));
}

const CASES = [
  {
    name: "choice-3",
    state: "The package arrived broken and I want my money back.",
    questions: [{
      type: "choice",
      instructions: "What does the customer want?",
      options: ["refund", "track_order", "cancel_order"],
      criteria: {
        refund: "Return the purchase price.",
        track_order: "Find the delivery status.",
        cancel_order: "Cancel an order before delivery.",
      },
    }],
  },
  {
    name: "noul",
    state: "The patient was admitted with two weeks of productive cough and a temperature of 38.6 C.",
    questions: [{
      type: "noul",
      instructions: "Does the patient have a fever?",
      criteria: { true: "yes, a fever is documented", false: "no, no fever is documented" },
    }],
  },
  {
    name: "score-4",
    state: "The build has failed every night this week and the release is blocked.",
    questions: [{
      type: "score",
      instructions: "How severe is the problem?",
      options: ["cosmetic", "minor", "moderate", "critical"],
    }],
  },
  {
    name: "unicode-state",
    state: {
      patient: "Zoë Ångström",
      note: "Ünïcode ✓ 東京 — refund please",
      order: { id: 42, refunds: [1, 2], urgent: true },
    },
    questions: [{
      type: "choice",
      instructions: "Which queue should receive this?",
      options: ["refund", "replacement", "escalation"],
      criteria: {
        refund: "return the money",
        replacement: "send a new unit",
        escalation: "manager review",
      },
    }],
  },
  {
    name: "overlong-refusal",
    state: "The package arrived broken. ".repeat(2400),
    questions: [{ type: "noul", instructions: "Is the package broken?" }],
  },
];

async function main() {
  mkdirSync(CACHE, { recursive: true });
  mkdirSync(FIXTURES, { recursive: true });
  const modelPath = await download(FILE);
  for (const shard of SHARDS) await download(shard);
  for (const file of TOKENIZER_FILES) await download(file);
  const config = JSON.parse(readFileSync(join(CACHE, "config.json"), "utf8"));
  const kvCacheDim = config?.text_config?.head_dim;
  if (!Number.isInteger(kvCacheDim) || kvCacheDim <= 0) {
    throw new Error(`config.json has no text_config.head_dim: ${kvCacheDim}`);
  }

  const tokenizer = await AutoTokenizer.from_pretrained(CACHE, { progress_callback: () => {} });
  const encode = (text) =>
    Array.from(tokenizer(text, { add_special_tokens: false }).input_ids.data, Number);

  const session = await ort.InferenceSession.create(modelPath, {
    executionProviders: ["cpu"],
    graphOptimizationLevel: "all",
  });
  const inputs = metadataList(session.inputMetadata);
  const outputs = metadataList(session.outputMetadata);
  console.log("input names", inputs.map((input) => input.name).join(", "));

  const probePrompt = buildJptPrompt("", { type: "noul" });
  const probeIds = encode(probePrompt);
  const labelIds = {};
  for (const label of "ABCDEFGHIJKLMNOPQRSTUVWXYZ") {
    const full = encode(`${probePrompt} ${label}`);
    if (full.length !== probeIds.length + 1) {
      throw new Error(`label ${label} is not one token after the probe prompt`);
    }
    labelIds[label] = full[full.length - 1];
  }

  const nativeValidation = JSON.parse(readFileSync(await download("native-validation.json"), "utf8"));
  const reference = nativeValidation.cases.find((item) => item.id === "refund");

  const fixtureCases = [];
  let vocabSize = 0;
  for (const definition of CASES) {
    const normalized = normalizeQuestions(definition.questions);
    const questions = [];
    for (const question of normalized) {
      const prompt = buildJptPrompt(definition.state, question);
      const ids = encode(prompt);
      if (ids.length > MAX_LEN) {
        questions.push({ requiredLength: ids.length });
        console.log("case", definition.name, "requiredLength", ids.length, "refused");
        continue;
      }
      const specs = jptStateInputs(session.inputMetadata, {
        ids, dims: { kv_cache_dim: kvCacheDim },
      });
      const feeds = Object.fromEntries(specs.map((spec) =>
        [spec.name, new ort.Tensor(spec.type, spec.data, spec.dims)]));
      const started = Date.now();
      const out = await session.run(feeds);
      console.log("ran", definition.name, "length", ids.length, "in", Date.now() - started, "ms");
      const logits = out.logits;
      const length = ids.length;
      const vocab = logits.dims[2];
      vocabSize = vocab;
      const row = await tensorRow(logits, length - 1);
      const count = question.type === "noul" ? 2 : question.options.length;
      const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".slice(0, count).split("");
      const optionIds = letters.map((label) => labelIds[label]);
      const optionLogits = optionIds.map((id) => row.at(id));
      const [answer] = jptAnswersFromLogits({
        logits: [optionLogits], questions: [question], temperature: TEMPERATURE,
      });
      const top = [];
      for (let id = 0; id < vocab; id++) {
        const value = row.at(id);
        if (top.length < 5 || value > top[top.length - 1].logit) {
          top.push({ id, logit: value });
          top.sort((a, b) => b.logit - a.logit);
          if (top.length > 5) top.pop();
        }
      }
      questions.push({
        type: question.type,
        prompt,
        ids,
        positionIds: reshape(Array.from({ length: 3 * length }, (_, i) => i % length), length),
        labelIds: optionIds,
        optionLogits,
        probabilities: Object.values(answer.probabilities),
        answer,
        answerPositionTop: top.map((item) => ({
          id: item.id,
          token: tokenizer.decode([item.id], { skip_special_tokens: false }),
          logit: Number(item.logit.toFixed(6)),
        })),
      });
      console.log("case", definition.name, question.type, "length", length, "vocab", vocab,
        "answer", JSON.stringify(answer.choice ?? answer.noul ?? answer.score));
    }
    fixtureCases.push({
      name: definition.name,
      state: definition.state,
      questionDefs: definition.questions,
      questions,
    });
  }

  const referenceQuestion = fixtureCases[0].questions[0];
  if (referenceQuestion.prompt !== reference.prompt) {
    throw new Error("the rebuilt prompt does not match native-validation.json byte-for-byte");
  }
  if (JSON.stringify(referenceQuestion.ids) !== JSON.stringify(reference.inputIds)) {
    throw new Error("the rebuilt input ids do not match native-validation.json");
  }
  if (JSON.stringify(referenceQuestion.labelIds) !== JSON.stringify(reference.labelIds)) {
    throw new Error("the label ids do not match native-validation.json");
  }
  referenceQuestion.optionLogits.forEach((value, i) => {
    if (Math.abs(value - reference.logits[i]) > 1) {
      throw new Error(`option logit ${i} differs from native-validation.json by more than 1`);
    }
    if (Math.abs(referenceQuestion.probabilities[i] - reference.scores[i]) > 0.01) {
      throw new Error(`option probability ${i} differs from native-validation.json`);
    }
  });

  const fixture = {
    model: MODEL,
    revision: REVISION,
    file: FILE,
    temperature: TEMPERATURE,
    maxLen: MAX_LEN,
    vocabSize,
    kvCacheDim,
    graph: { inputs, outputs },
    labelProbe: { prompt: probePrompt, ids: probeIds, labelIds },
    nativeValidation: {
      id: reference.id,
      prompt: reference.prompt,
      inputIds: reference.inputIds,
      labelIds: reference.labelIds,
      logits: reference.logits,
      scores: reference.scores,
    },
    cases: fixtureCases,
  };
  const path = join(FIXTURES, "jpt-protocol.json");
  writeFileSync(path, `${JSON.stringify(fixture, null, 1)}\n`);
  console.log("wrote", path);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
