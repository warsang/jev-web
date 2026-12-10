import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import {
  PPLX_CODES,
  PPLX_DEFAULTS,
  PPLX_DEFAULT_FILE,
  PPLX_DEFAULT_MODEL,
  PPLX_DEFAULT_REVISION,
  PPLX_MARKER,
  PPLX_MAX_LEN,
  PPLX_SEPARATOR,
  PPLX_TEMPERATURE,
  buildPplxPrompt,
  createPplxDecider,
  pplxAnswersFromLogits,
  pplxCodeForIndex,
  pplxQuestionDef,
  pplxStateInputs,
  renderPplxContent,
} from "../src/pplx.mjs";
import {
  PPLX_CONV_DIMS,
  PPLX_RECURRENT_DIMS,
  PPLX_STATE_LAYERS,
  PPLX_SYSTEM_PROMPT,
} from "../src/pplx/constants.mjs";
import { pplxContextText, pplxQuestionText } from "../src/pplx/protocol.mjs";
import { normalizeQuestions } from "../src/questions.mjs";
import { setOptionalFailureHook } from "../src/util.mjs";

const fixture = JSON.parse(readFileSync(
  fileURLToPath(new URL("./fixtures/pplx-protocol.json", import.meta.url)), "utf8"));

const fixtureCase = (name) => fixture.cases.find((entry) => entry.name === name);
const allQuestions = fixture.cases.flatMap((entry) => entry.questions);
const encoder = new TextEncoder();

class Tensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

function normalizeOne(question) {
  return normalizeQuestions([question])[0];
}

function assertClose(actual, expected, tolerance, message) {
  assert.ok(Math.abs(actual - expected) <= tolerance,
    `${message}: ${actual} != ${expected} (tolerance ${tolerance})`);
}

function assertDistribution(actual, expected, tolerance, message) {
  assert.deepEqual(Object.keys(actual), Object.keys(expected), `${message}: keys`);
  for (const key of Object.keys(expected)) {
    assertClose(actual[key], expected[key], tolerance, `${message}.${key}`);
  }
}

function assertAnswer(actual, expected, where) {
  assert.equal(actual.type, expected.type, `${where}: type`);
  if (expected.type === "choice") {
    assert.equal(actual.choice, expected.choice, `${where}: choice`);
    assert.equal(actual.index, Object.keys(expected.probabilities).indexOf(expected.choice),
      `${where}: index`);
    assertDistribution(actual.probabilities, expected.probabilities, 1e-4, `${where}: probabilities`);
    assertClose(actual.confidence, expected.confidence, 1e-4, `${where}: confidence`);
  } else if (expected.type === "noul") {
    assertClose(actual.noul, expected.noul, 1e-4, `${where}: noul`);
    const values = Object.values(actual.probabilities);
    assertClose(actual.confidence, Math.max(...values), 1e-12, `${where}: confidence`);
    assertClose(values.reduce((a, b) => a + b, 0), 1, 1e-9, `${where}: distribution`);
  } else {
    assertClose(actual.score, expected.score, 1e-4, `${where}: score`);
    assert.deepEqual(actual.legend, expected.legend, `${where}: legend`);
    const values = Object.values(actual.probabilities);
    assert.equal(actual.level, values.indexOf(Math.max(...values)), `${where}: level`);
    assertDistribution(actual.probabilities, expected.probabilities, 1e-4, `${where}: probabilities`);
    assertClose(actual.confidence, expected.confidence, 1e-4, `${where}: confidence`);
  }
}

function fixtureTokenizer(items) {
  const texts = new Map();
  for (const item of items) {
    texts.set(item.context, item.contextIds);
    texts.set(item.questionText, item.questionIds);
  }
  texts.set(PPLX_MARKER, [fixture.tokenizer.markerId]);
  texts.set(PPLX_SEPARATOR, [fixture.tokenizer.separatorId]);
  const tok = (text) => {
    const ids = texts.get(text);
    if (!ids) {
      throw new Error(`the fixture tokenizer has no ids for ${JSON.stringify(String(text).slice(0, 40))}`);
    }
    return { input_ids: { data: BigInt64Array.from(ids, BigInt) } };
  };
  tok.pad_token_id = 0;
  return tok;
}

function responseFor(value) {
  if (value === null) return { ok: false, status: 404 };
  return {
    ok: true,
    status: 200,
    arrayBuffer: async () => encoder.encode(JSON.stringify(value)).buffer,
  };
}

function missingResponse() {
  return { ok: false, status: 404 };
}

function graphMetadata() {
  return fixture.graph.inputs.map((entry) => ({ name: entry.name, type: entry.type, dims: entry.dims }));
}

function defaultJoint() {
  return {
    version: 4,
    template: "joint-chunked-readout-v1",
    marker: PPLX_MARKER,
    separator: PPLX_SEPARATOR,
  };
}

function replaySession(caseEntry, log = {}) {
  log.runs = [];
  log.released = 0;
  let cursor = 0;
  return {
    inputMetadata: graphMetadata(),
    async run(inputs) {
      const item = caseEntry.questions[cursor++];
      assert.ok(item, "more forward passes than fixture questions");
      log.runs.push({ item, inputs });
      return {
        logits: new Tensor("float32", Float32Array.from(item.logits), [1, 1, item.logits.length]),
      };
    },
    async release() {
      log.released += 1;
    },
  };
}

async function makeDecider({
  items = allQuestions,
  session = { inputMetadata: [], run: async () => ({}) },
  config = {},
  joint = defaultJoint(),
  options = {},
} = {}) {
  const sessionCalls = [];
  const progress = [];
  const decider = await createPplxDecider({
    ort: { Tensor },
    transformers: {
      AutoTokenizer: {
        from_pretrained: async (model, tokenizerOptions) => {
          tokenizerOptions.progress_callback();
          return fixtureTokenizer(items);
        },
      },
    },
    fetchImpl: async (url) => {
      const name = String(url);
      if (name.endsWith("decision_config.json")) return responseFor(config);
      if (name.endsWith("joint_config.json")) return responseFor(joint);
      throw new Error(`unexpected fetch ${name}`);
    },
    device: "wasm",
    sessionFactory: async (url, opts) => {
      sessionCalls.push({ url, opts });
      return session;
    },
    onProgress: (event) => progress.push(event),
    ...options,
  });
  return { decider, sessionCalls, progress };
}

function externalDataModelBytes(names) {
  const key = [0x0a, 0x08, ...encoder.encode("location"), 0x12];
  const parts = [];
  for (const name of names) {
    const bytes = encoder.encode(name);
    parts.push(Uint8Array.from([...key, bytes.length, ...bytes]));
  }
  const total = parts.reduce((size, part) => size + part.length, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  return out;
}

test("the fixture pins the checkpoint, the protocol and the code table", () => {
  assert.equal(fixture.model, PPLX_DEFAULT_MODEL);
  assert.equal(fixture.revision, PPLX_DEFAULT_REVISION);
  assert.equal(fixture.file, PPLX_DEFAULT_FILE);
  assert.equal(fixture.temperature, PPLX_TEMPERATURE);
  assert.equal(fixture.maxLen, PPLX_MAX_LEN);
  assert.equal(fixture.marker, PPLX_MARKER);
  assert.equal(fixture.separator, PPLX_SEPARATOR);
  assert.equal(fixture.systemPrompt, PPLX_SYSTEM_PROMPT);
  assert.equal(fixture.exportInfo.temperature, PPLX_TEMPERATURE);
  assert.equal(fixture.exportInfo.protocol, "joint-chunked-readout-v1 version 4, separate questions");
  assert.equal(fixture.jointConfig.template, "joint-chunked-readout-v1");
  assert.equal(fixture.jointConfig.version, 4);
  assert.equal(PPLX_DEFAULTS.temperature, PPLX_TEMPERATURE);
  assert.equal(PPLX_DEFAULTS.maxLen, PPLX_MAX_LEN);
  assert.equal(PPLX_MAX_LEN, 2048);
  assert.equal(PPLX_TEMPERATURE, 1.3302962111834522);
  assert.equal(PPLX_CODES.length, 255);
  assert.equal(new Set(PPLX_CODES).size, 255);
  assert.equal(PPLX_CODES[0], "A");
  assert.equal(PPLX_CODES[25], "Z");
  assert.equal(PPLX_CODES[26], "AA");
  assert.equal(PPLX_CODES[254], "JT");
  assert.deepEqual(fixture.codes, PPLX_CODES);
  assert.equal(pplxCodeForIndex(0), "A");
  assert.equal(pplxCodeForIndex(254), "JT");
  assert.equal(pplxCodeForIndex(255), undefined);
  assert.equal(fixture.sha256["model.onnx"],
    "de80f88d5877e2ccfd87de6e43581a82fb8283ba0ded984c0b7383a4c283946e");
});

test("the graph metadata is the state layout the decider zeroes", () => {
  const stateInputs = fixture.graph.inputs.filter((entry) => entry.name.startsWith("past."));
  assert.equal(stateInputs.length, 48);
  assert.equal(PPLX_STATE_LAYERS.length, 24);
  const expected = PPLX_STATE_LAYERS.flatMap((layer) => [
    `past.${layer}.conv`,
    `past.${layer}.recurrent`,
  ]).sort();
  assert.deepEqual(stateInputs.map((entry) => entry.name).sort(), expected);
  for (const entry of stateInputs) {
    const dims = entry.name.endsWith(".conv") ? PPLX_CONV_DIMS : PPLX_RECURRENT_DIMS;
    assert.deepEqual(entry.dims, dims, entry.name);
  }
  assert.equal(fixture.graph.inputs.some((entry) => entry.name === "input_ids"), true);
  assert.equal(fixture.graph.inputs.some((entry) => entry.name === "position_ids"), true);
  assert.equal(fixture.graph.outputs.length, 49);
  assert.ok(fixture.graph.outputs.includes("logits"));
  assert.equal(fixture.graph.outputs.filter((name) => name === "logits").length, 1);
  assert.equal(fixture.tokenizer.markerId, 248062);
  assert.equal(fixture.tokenizer.separatorId, 248061);
});

test("buildPplxPrompt reproduces every recorded prompt string", () => {
  for (const caseEntry of fixture.cases) {
    for (const item of caseEntry.questions) {
      const def = pplxQuestionDef(normalizeOne(item.question));
      assert.deepEqual(def, item.questionDef, `${caseEntry.name}: questionDef`);
      assert.equal(buildPplxPrompt(caseEntry.state, def), item.prompt, `${caseEntry.name}: prompt`);
      assert.equal(buildPplxPrompt(caseEntry.state, def),
        `${pplxContextText(caseEntry.state)}${PPLX_SEPARATOR}${pplxQuestionText(def)}${PPLX_MARKER}`);
      assert.equal(item.prompt.endsWith(PPLX_MARKER), true);
      assert.equal(item.prompt.indexOf(PPLX_MARKER), item.prompt.length - PPLX_MARKER.length);
    }
  }
  const item = fixtureCase("choice3").questions[0];
  assert.ok(item.prompt.startsWith(
    `<|im_start|>system\n${PPLX_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nState:\n`));
  assert.equal(item.questionText,
    "Question:\nWhich product area is the message about?\nOptions:\n"
    + "A: refund & dispute: Refunds, disputes and chargebacks\n"
    + "B: pin & security\n"
    + "C: top-up: Adding credit to the account");
  assert.equal(fixtureCase("unicode-object").questions[0].prompt.includes("Zo\u00eb M\u00fcller"), true);
  assert.equal(fixtureCase("unicode-object").questions[0].prompt.includes('{"customer": "Zo\u00eb M\u00fcller"'), true);
});

test("renderPplxContent serializes every JSON kind like the reference", () => {
  assert.equal(renderPplxContent("plain"), "plain");
  assert.equal(renderPplxContent(null), "null");
  assert.equal(renderPplxContent(undefined), "null");
  assert.equal(renderPplxContent(true), "true");
  assert.equal(renderPplxContent(false), "false");
  assert.equal(renderPplxContent(3), "3");
  assert.equal(renderPplxContent(1.5), "1.5");
  assert.equal(renderPplxContent(Number.NaN), "NaN");
  assert.equal(renderPplxContent([1, "a", null]), `[1, "a", null]`);
  assert.equal(renderPplxContent({ a: 1, b: ["x"], c: { d: true } }),
    `{"a": 1, "b": ["x"], "c": {"d": true}}`);
  assert.throws(() => renderPplxContent(() => 1), /unsupported JSON value function/);
  const unicode = fixtureCase("unicode-object").state;
  const rendered = renderPplxContent(unicode);
  assert.ok(rendered.startsWith('{"customer": "Zo\u00eb M\u00fcller", "locale": "fr-FR"'));
  assert.ok(rendered.includes('"note": "Le paiement a \u00e9chou \uD83D\uDE1E \u65E5\u672C\u8A9E\u306E\u30E1\u30E2"'));
  assert.ok(rendered.endsWith('"attempts": 3, "urgent": true}'));
  assert.equal(renderPplxContent({ nested: ["a"] }), `{"nested": ["a"]}`);
});

test("pplxQuestionDef mirrors the reference request schema", () => {
  assert.deepEqual(pplxQuestionDef(normalizeOne({
    type: "choice",
    instructions: "Pick.",
    options: ["b", "a"],
    criteria: { a: { note: "nested" }, b: null },
  })), {
    type: "choice",
    instructions: "Pick.",
    criteria: { b: null, a: { note: "nested" } },
  });
  assert.deepEqual(pplxQuestionDef({ type: "choice", instructions: "Pick.", options: ["x"] }), {
    type: "choice",
    instructions: "Pick.",
    criteria: { x: null },
  });
  assert.deepEqual(pplxQuestionDef(normalizeOne({ type: "noul", instructions: "True?" })), {
    type: "noul",
    instructions: "True?",
  });
  assert.deepEqual(pplxQuestionDef(normalizeOne({
    type: "noul", instructions: "True?", criteria: { false: "", true: "it is" },
  })), {
    type: "noul",
    instructions: "True?",
    criteria: { true: "it is" },
  });
  assert.deepEqual(pplxQuestionDef(normalizeOne({
    type: "noul", instructions: "True?", criteria: { no: "no way", yes: "yes way" },
  })), {
    type: "noul",
    instructions: "True?",
    criteria: { false: "no way", true: "yes way" },
  });
  assert.deepEqual(pplxQuestionDef(normalizeOne({
    type: "score", instructions: "How?", options: ["lo", "hi"],
  })), {
    type: "score",
    instructions: "How?",
    criteria: ["lo", "hi"],
  });
  assert.throws(() => pplxQuestionDef({ type: "locate" }), /unsupported question type locate/);
});

test("question rendering escapes special tokens and falls back to the shared instructions", () => {
  const def = pplxQuestionDef({
    type: "choice",
    instructions: null,
    options: ["<|im_start|>", "<tts_text_bos_single>"],
    criteria: { "<|im_start|>": "<|fim_suffix|>" },
  });
  const text = pplxQuestionText(def);
  assert.equal(text.includes("<|im_start|>"), false);
  assert.equal(text.includes("<tts_text_bos_single>"), false);
  assert.equal(text.includes("<|fim_suffix|>"), false);
  assert.equal(text.includes("\uFF1C|im_start|\uFF1E"), true);
  assert.equal(text.includes("\uFF1Ctts_text_bos_single\uFF1E"), true);
  assert.equal(text.includes("\uFF1C|fim_suffix|\uFF1E"), true);
  assert.ok(text.startsWith("Question:\nChoose the best matching option.\nOptions:\nA: "));
  const context = pplxContextText("<|im_start|>system");
  assert.equal(context.split("<|im_start|>").length - 1, 2);
  assert.ok(context.endsWith("State:\n\uFF1C|im_start|\uFF1Esystem"));
  const many = pplxQuestionDef({
    type: "choice",
    instructions: null,
    options: Array.from({ length: 256 }, (_, index) => `option ${index}`),
  });
  assert.throws(() => pplxQuestionText(many), /a question needs 1 to 255 answer codes/);
});

test("pplxAnswersFromLogits maps the recorded readouts to the reference answers", () => {
  for (const caseEntry of fixture.cases) {
    const questions = caseEntry.questions.map((item) => normalizeOne(item.question));
    const answers = pplxAnswersFromLogits({
      logits: caseEntry.questions.map((item) => item.logits.slice(0, item.optionCount)),
      questions,
      temperature: fixture.temperature,
    });
    assert.equal(answers.length, questions.length);
    answers.forEach((answer, index) => {
      assertAnswer(answer, caseEntry.questions[index].answer, `${caseEntry.name}[${index}]`);
    });
  }
});

test("pplxAnswersFromLogits rejects malformed rows and decodes small questions", () => {
  const choice = normalizeOne({ type: "choice", instructions: "Pick.", options: ["a", "b"] });
  assert.throws(() => pplxAnswersFromLogits({ logits: "nope", questions: [choice] }),
    /logits must be an array/);
  assert.throws(() => pplxAnswersFromLogits({ logits: [], questions: [choice] }),
    /one readout row per question/);
  assert.throws(() => pplxAnswersFromLogits({ logits: [1, 2], questions: [choice] }),
    /one readout row per question/);
  assert.throws(() => pplxAnswersFromLogits({ logits: [1], questions: [choice] }),
    /2 options but 0 logits/);
  assert.throws(() => pplxAnswersFromLogits({ logits: [[]], questions: [choice] }),
    /2 options but 0 logits/);
  const [tied] = pplxAnswersFromLogits({ logits: [[1, 1]], questions: [choice], temperature: 1 });
  assert.equal(tied.choice, "a");
  assert.equal(tied.index, 0);
  assertClose(tied.confidence, 0, 1e-12, "a tie carries no confidence");
  const [hot] = pplxAnswersFromLogits({ logits: [[4, 0]], questions: [choice], temperature: 2 });
  const [cold] = pplxAnswersFromLogits({ logits: [[4, 0]], questions: [choice], temperature: 0.5 });
  assert.ok(hot.probabilities.b > cold.probabilities.b);
  const single = { type: "choice", instructions: "Only.", options: ["solo"] };
  const [one] = pplxAnswersFromLogits({ logits: [[1]], questions: [single] });
  assert.equal(one.confidence, 1);
  assert.equal(one.probabilities.solo, 1);
  const [noul] = pplxAnswersFromLogits({
    logits: [[0.4, 0.6]],
    questions: [normalizeOne({ type: "noul", instructions: "True?", options: ["nope", "yep"] })],
  });
  assertClose(noul.noul, noul.probabilities.yep, 1e-12, "noul is p(slot 1)");
  assert.equal(noul.probabilities.nope + noul.probabilities.yep, 1);
  const [score] = pplxAnswersFromLogits({
    logits: [[0, 5]],
    questions: [normalizeOne({ type: "score", instructions: "How?", options: ["lo", "hi"] })],
  });
  assert.deepEqual(score.legend, { "0": "lo", "1": "hi" });
  assert.ok(score.score > 0.9);
  assert.equal(score.level, 1);
});

test("pplxStateInputs zeroes the graph's own state tensors", () => {
  const inputs = pplxStateInputs({ inputMetadata: graphMetadata() }, Tensor);
  assert.equal(Object.keys(inputs).length, 48);
  for (const [name, tensor] of Object.entries(inputs)) {
    assert.equal(tensor.type, "float32");
    assert.deepEqual(tensor.dims, name.endsWith(".conv") ? PPLX_CONV_DIMS : PPLX_RECURRENT_DIMS);
    assert.equal(tensor.data.length, tensor.dims.reduce((a, b) => a * b, 1));
    assert.ok(tensor.data.every((value) => value === 0));
  }
  const fromShape = pplxStateInputs({
    inputMetadata: [{ name: "past.0.conv", shape: ["batch_size", "past_sequence_length", "kv_cache_dim"] }],
  }, Tensor);
  assert.deepEqual(fromShape["past.0.conv"].dims, [1, 0, 256]);
  assert.equal(fromShape["past.0.conv"].data.length, 0);
  const fromMap = pplxStateInputs({
    inputMetadata: new Map([
      ["past.7.recurrent", { dims: ["batch_size", 32, 128, 128] }],
      ["input_ids", { dims: ["batch_size", "past_sequence_length"] }],
    ]),
  }, Tensor);
  assert.deepEqual(Object.keys(fromMap), ["past.7.recurrent"]);
  assert.deepEqual(fromMap["past.7.recurrent"].dims, [1, 32, 128, 128]);
  const named = pplxStateInputs({
    inputMetadata: new Map([
      ["past.2.conv", { name: "past.2.conv", dims: ["batch_size", 8192, 3] }],
    ]),
  }, Tensor);
  assert.deepEqual(Object.keys(named), ["past.2.conv"]);
  assert.throws(() => pplxStateInputs({ inputMetadata: new Map([["past.3.conv", null]]) }, Tensor),
    /has no dimensions/);
  const fromSet = pplxStateInputs({
    inputMetadata: new Set([{ name: "past.4.conv", dims: ["batch_size", 8192, 3] }]),
  }, Tensor);
  assert.deepEqual(Object.keys(fromSet), ["past.4.conv"]);
  const fallback = pplxStateInputs(null, Tensor);
  assert.equal(Object.keys(fallback).length, 48);
  assert.deepEqual(fallback["past.30.conv"].dims, PPLX_CONV_DIMS);
  assert.deepEqual(fallback["past.30.recurrent"].dims, PPLX_RECURRENT_DIMS);
  const noState = pplxStateInputs({ inputMetadata: [null, { name: "input_ids", dims: [1, 4] }] }, Tensor);
  assert.equal(Object.keys(noState).length, 48);
  const numeric = pplxStateInputs({ inputMetadata: [{ name: "past.1.conv", dims: ["batch_size", 2, "4"] }] }, Tensor);
  assert.deepEqual(numeric["past.1.conv"].dims, [1, 2, 4]);
  assert.throws(() => pplxStateInputs({ inputMetadata: [{ name: "past.0.conv" }] }, Tensor),
    /has no dimensions/);
  assert.throws(() => pplxStateInputs({ inputMetadata: [{ name: "past.0.conv", dims: ["mystery"] }] }, Tensor),
    /unsupported graph dimension "mystery"/);
  assert.throws(() => pplxStateInputs({ inputMetadata: [{ name: "past.0.conv", dims: [-1] }] }, Tensor),
    /unsupported graph dimension -1/);
});

test("createPplxDecider replays the recorded ids, positions and logits", async () => {
  for (const caseEntry of fixture.cases) {
    const log = {};
    const items = caseEntry.questions;
    const { decider, sessionCalls } = await makeDecider({
      items,
      session: replaySession(caseEntry, log),
      config: { format_version: 2, attention_mode: "noncausal_full_attention" },
      joint: defaultJoint(),
    });
    assert.equal(decider.info.family, "pplx");
    assert.equal(decider.info.model, PPLX_DEFAULT_MODEL);
    assert.equal(decider.info.revision, PPLX_DEFAULT_REVISION);
    assert.equal(decider.info.file, PPLX_DEFAULT_FILE);
    assert.equal(decider.info.device, "wasm");
    assert.equal(decider.info.maxLen, PPLX_MAX_LEN);
    assert.equal(decider.info.temperature, PPLX_TEMPERATURE);
    assert.match(decider.info.configSource, /decision_config\.json$/);
    assert.equal(sessionCalls.length, 1);
    assert.equal(sessionCalls[0].url,
      `https://huggingface.co/${PPLX_DEFAULT_MODEL}/resolve/${PPLX_DEFAULT_REVISION}/model.onnx`);

    const result = await decider.decide(caseEntry.state, items.map((item) => item.question));
    assert.equal(log.runs.length, items.length, "one forward per question");
    assert.equal(result.truncated, false);
    assert.equal(result.length, items.reduce((total, item) => total + item.ids.length, 0));
    assert.deepEqual(result.prompts, items.map((item) => item.prompt));
    assert.ok(Number.isFinite(result.timings.totalMs));
    assert.ok(Number.isFinite(result.timings.runMs));

    log.runs.forEach(({ item, inputs }, index) => {
      assert.equal(inputs.input_ids.type, "int64");
      assert.deepEqual(inputs.input_ids.dims, [1, item.ids.length]);
      assert.deepEqual(Array.from(inputs.input_ids.data, Number), item.ids);
      assert.equal(inputs.position_ids.type, "int64");
      assert.deepEqual(inputs.position_ids.dims, [3, 1, item.ids.length]);
      const positions = Array.from(inputs.position_ids.data, Number);
      for (let section = 0; section < 3; section++) {
        assert.deepEqual(
          positions.slice(section * item.ids.length, (section + 1) * item.ids.length),
          item.positions);
      }
      for (const entry of fixture.graph.inputs.filter((metadata) => metadata.name.startsWith("past."))) {
        const tensor = inputs[entry.name];
        assert.ok(tensor, `${caseEntry.name}: ${entry.name}`);
        assert.deepEqual(tensor.dims, entry.dims);
        assert.ok(tensor.data.every((value) => value === 0), `${entry.name} is all zero`);
      }
      assertAnswer(result.answers[index], item.answer, `${caseEntry.name}[${index}]`);
    });

    await decider.dispose();
    assert.equal(log.released, 1);
  }
});

test("a prompt over the window is refused without truncation", async () => {
  const caseEntry = fixture.cases[0];
  const log = {};
  const { decider } = await makeDecider({
    session: replaySession(caseEntry, log),
    options: { maxLen: 32 },
  });
  await assert.rejects(
    decider.decide(caseEntry.state, [caseEntry.questions[0].question]),
    /over the maximum context length of 32 tokens; nothing is truncated/);
  assert.equal(log.runs.length, 0, "nothing was forwarded");
  await decider.dispose();

  const overlong = fixture.overLong;
  const longCalls = [];
  const long = await makeDecider({
    options: {
      transformers: {
        AutoTokenizer: {
          from_pretrained: async () => (text) => {
            if (text === PPLX_MARKER) {
              return { input_ids: { data: BigInt64Array.from([fixture.tokenizer.markerId], BigInt) } };
            }
            if (text === PPLX_SEPARATOR) {
              return { input_ids: { data: BigInt64Array.from([fixture.tokenizer.separatorId], BigInt) } };
            }
            if (text === pplxContextText(overlong.state)) {
              return { input_ids: { data: BigInt64Array.from({ length: overlong.contextLength }, (_, i) => BigInt(i)) } };
            }
            if (text === pplxQuestionText(overlong.questionDef)) {
              return { input_ids: { data: BigInt64Array.from({ length: overlong.questionLength }, (_, i) => BigInt(i)) } };
            }
            throw new Error("unexpected over-long tokenization");
          },
        },
      },
      sessionFactory: async () => {
        longCalls.push(1);
        return { inputMetadata: [], run: async () => ({}) };
      },
    },
  });
  await assert.rejects(
    long.decider.decide(overlong.state, [overlong.question]),
    new RegExp(`has ${overlong.tokens} tokens, over the maximum context length of ${overlong.maxLen} tokens`));
  assert.equal(overlong.tokens, overlong.contextLength + overlong.questionLength + 2);
  assert.equal(longCalls.length, 1);
  await long.decider.dispose();
});

test("the tokenizer must spell the marker and the separator as one token each", async () => {
  const make = (tokens) => ({
    AutoTokenizer: {
      from_pretrained: async () => (text) => ({
        input_ids: { data: BigInt64Array.from(tokens(text), BigInt) },
      }),
    },
  });
  await assert.rejects(createPplxDecider({
    ort: { Tensor },
    transformers: make(() => [1, 2]),
    fetchImpl: async () => missingResponse(),
    device: "wasm",
    sessionFactory: async () => ({ inputMetadata: [] }),
  }), /<\|fim_suffix\|> is not a single token/);
  await assert.rejects(createPplxDecider({
    ort: { Tensor },
    transformers: make((text) => (text === PPLX_MARKER ? [1] : [2, 3])),
    fetchImpl: async () => missingResponse(),
    device: "wasm",
    sessionFactory: async () => ({ inputMetadata: [] }),
  }), /<\|fim_middle\|> is not a single token/);
});

test("the decider retries once on wasm when webgpu cannot open the graph", async () => {
  const caseEntry = fixture.cases[0];
  const log = {};
  const attempts = [];
  const session = replaySession(caseEntry, log);
  const { decider, progress } = await makeDecider({
    items: caseEntry.questions,
    session,
    options: {
      device: "auto",
      scope: { navigator: { gpu: {} } },
      sessionFactory: async (url, opts) => {
        attempts.push(opts.executionProviders);
        if (attempts.length === 1) throw new Error("no adapter");
        return session;
      },
    },
  });
  assert.deepEqual(attempts, [["webgpu", "wasm"], ["wasm"]]);
  assert.equal(decider.info.device, "wasm");
  assert.equal(progress.length, 1);
  assert.match(progress[0].phase, /webgpu unavailable \(no adapter\) — retrying on wasm/);
  const result = await decider.decide(caseEntry.state, caseEntry.questions.map((item) => item.question));
  assert.equal(result.answers.length, 1);
  await decider.dispose();
});

test("a wasm failure and a failed webgpu retry both surface", async () => {
  const transformers = { AutoTokenizer: { from_pretrained: async () => fixtureTokenizer(allQuestions) } };
  await assert.rejects(createPplxDecider({
    ort: { Tensor },
    transformers,
    fetchImpl: async () => missingResponse(),
    device: "wasm",
    sessionFactory: async () => {
      throw new Error("wasm boom");
    },
  }), /wasm boom/);
  await assert.rejects(createPplxDecider({
    ort: { Tensor },
    transformers,
    fetchImpl: async () => missingResponse(),
    device: "webgpu",
    sessionFactory: async () => {
      throw new Error("still broken");
    },
  }), /still broken/);
  await assert.rejects(createPplxDecider({
    ort: { Tensor },
    transformers,
    fetchImpl: async () => missingResponse(),
    device: "webgpu",
    sessionFactory: async () => {
      throw undefined;
    },
  }), (error) => error === undefined);

  const phases = [];
  await assert.rejects(createPplxDecider({
    ort: { Tensor },
    transformers,
    fetchImpl: async () => missingResponse(),
    device: "webgpu",
    onProgress: (event) => phases.push(event),
    sessionFactory: async () => {
      throw { code: 7 };
    },
  }), (error) => error?.code === 7);
  assert.match(phases[0].phase, /webgpu unavailable \(\[object Object\]\) — retrying on wasm/);
});

test("device resolution follows the injected scope and the explicit option", async () => {
  const seen = [];
  const session = { inputMetadata: [], run: async () => ({}) };
  const make = (options) => createPplxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => fixtureTokenizer(allQuestions) } },
    fetchImpl: async () => missingResponse(),
    sessionFactory: async (url, opts) => {
      seen.push({ url, providers: opts.executionProviders, optimization: opts.graphOptimizationLevel });
      return session;
    },
    ...options,
  });
  const gpu = await make({ device: "auto", scope: { navigator: { gpu: {} } } });
  assert.equal(gpu.info.device, "webgpu");
  const cpu = await make({ device: "auto", scope: {} });
  assert.equal(cpu.info.device, "wasm");
  const explicit = await make({ device: "webgpu", scope: {} });
  assert.equal(explicit.info.device, "webgpu");
  assert.deepEqual(seen.map((entry) => entry.providers),
    [["webgpu", "wasm"], ["wasm"], ["webgpu", "wasm"]]);
  assert.ok(seen.every((entry) => entry.optimization === "all"));
  assert.ok(seen.every((entry) => entry.url
    === `https://huggingface.co/${PPLX_DEFAULT_MODEL}/resolve/${PPLX_DEFAULT_REVISION}/model.onnx`));
  await gpu.dispose();
  await cpu.dispose();
  await explicit.dispose();
});

test("the runtime honours wasmPaths, the model file and a custom maxLen", async () => {
  const ort = { Tensor, env: { wasm: {} } };
  const { decider } = await makeDecider({
    session: { inputMetadata: [], run: async () => ({}) },
    options: {
      ort,
      wasmPaths: "https://cdn.example/ort/",
      file: "onnx/model_fp32.onnx",
      maxLen: 4096,
    },
  });
  assert.equal(ort.env.wasm.wasmPaths, "https://cdn.example/ort/");
  assert.equal(decider.info.file, "onnx/model_fp32.onnx");
  assert.equal(decider.info.maxLen, 4096);
  await decider.dispose();

  const failures = [];
  const restore = setOptionalFailureHook({ enabled: true, listener: (error) => failures.push(error) });
  const frozen = Object.freeze({ wasm: Object.freeze({}) });
  const throwingOrt = { Tensor, get env() { return frozen; } };
  const tolerant = await makeDecider({
    session: { inputMetadata: [], run: async () => ({}) },
    options: { ort: throwingOrt, wasmPaths: "https://cdn.example/ort/" },
  });
  restore();
  assert.equal(failures.length, 1);
  assert.match(String(failures[0]), /not extensible|read only/);
  await tolerant.decider.dispose();

  const invalidMax = await makeDecider({
    session: { inputMetadata: [], run: async () => ({}) },
    options: { maxLen: 0 },
  });
  assert.equal(invalidMax.decider.info.maxLen, PPLX_MAX_LEN);
  await invalidMax.decider.dispose();
});

test("the saved config is validated before any weight is fetched", async () => {
  const attempt = (config, joint) => makeDecider({
    session: { inputMetadata: [], run: async () => ({}) },
    config,
    joint,
  });
  const custom = await attempt(
    { format_version: 2, attention_mode: "noncausal_full_attention", temperature: 2.5 },
    defaultJoint());
  assert.equal(custom.decider.info.temperature, 2.5);
  assert.match(custom.decider.info.configSource, /decision_config\.json$/);
  await custom.decider.dispose();

  const absent = await attempt(null, null);
  assert.equal(absent.decider.info.temperature, PPLX_TEMPERATURE);
  assert.equal(absent.decider.info.configSource, null);
  await absent.decider.dispose();

  for (const [config, joint, pattern] of [
    [{ format_version: 1 }, defaultJoint(), /unsupported decision_config format_version 1/],
    [{ attention_mode: "causal" }, defaultJoint(), /unsupported attention_mode causal/],
    [{ codes: PPLX_CODES.slice(1) }, defaultJoint(), /answer codes differ/],
    [{ codes: PPLX_CODES.map((code, index) => (index === 0 ? "Z" : code)) }, defaultJoint(),
      /answer codes differ/],
    [{}, { ...defaultJoint(), version: 3 }, /joint-chunked-readout-v1 version 4 protocol/],
    [{}, { ...defaultJoint(), template: "old" }, /joint-chunked-readout-v1 version 4 protocol/],
    [{}, { ...defaultJoint(), marker: "<|fim_prefix|>" }, /joint-chunked-readout-v1 version 4 protocol/],
    [{}, { ...defaultJoint(), separator: "|" }, /joint-chunked-readout-v1 version 4 protocol/],
  ]) {
    await assert.rejects(attempt(config, joint), pattern);
  }
  const valid = await attempt(
    { format_version: 2, attention_mode: "noncausal_full_attention", codes: PPLX_CODES },
    defaultJoint());
  await valid.decider.dispose();
});

test("a config fetch failure falls back to the pinned defaults", async () => {
  const failures = [];
  const restore = setOptionalFailureHook({ enabled: true, listener: (error) => failures.push(error) });
  const { decider } = await makeDecider({
    session: { inputMetadata: [], run: async () => ({}) },
    options: {
      fetchImpl: async (url) => {
        if (String(url).endsWith("decision_config.json")) return { ok: false, status: 404 };
        throw new Error("joint config is unreachable");
      },
    },
  });
  restore();
  assert.equal(failures.length, 1);
  assert.match(String(failures[0]), /joint config is unreachable/);
  assert.equal(decider.info.temperature, PPLX_TEMPERATURE);
  assert.equal(decider.info.configSource, null);
  await decider.dispose();
});

test("the default session loader hands the external data shards to the graph", async () => {
  const shards = ["model.fp32.data_000", "model.fp32.data_001"];
  const modelBytes = externalDataModelBytes(shards);
  const fetched = [];
  const created = [];
  const progress = [];
  const ort = {
    Tensor,
    InferenceSession: {
      async create(bytes, options) {
        created.push({ bytes, options });
        return { inputMetadata: [], run: async () => ({}) };
      },
    },
  };
  const fetchImpl = async (url) => {
    fetched.push(url);
    if (String(url).endsWith("decision_config.json")) return responseFor({});
    if (String(url).endsWith("joint_config.json")) return responseFor(defaultJoint());
    const payload = String(url).endsWith("model.onnx") ? modelBytes : Uint8Array.from([1, 2, 3]);
    return {
      ok: true,
      status: 200,
      arrayBuffer: async () => payload.buffer.slice(payload.byteOffset, payload.byteOffset + payload.byteLength),
    };
  };
  const decider = await createPplxDecider({
    ort,
    transformers: { AutoTokenizer: { from_pretrained: async () => fixtureTokenizer(allQuestions) } },
    fetchImpl,
    device: "wasm",
    onProgress: (event) => progress.push(event),
  });
  assert.equal(created.length, 1);
  assert.equal(created[0].bytes.length, modelBytes.length);
  assert.deepEqual(created[0].options.externalData.map((entry) => entry.path), shards);
  assert.deepEqual(created[0].options.externalData.map((entry) => Array.from(entry.data)),
    [[1, 2, 3], [1, 2, 3]]);
  assert.ok(fetched.some((url) => url.endsWith("/model.fp32.data_000")));
  assert.ok(progress.some((event) => event.phase === "download"));
  await decider.dispose();

  const plain = [];
  await createPplxDecider({
    ort: {
      Tensor,
      InferenceSession: {
        async create(bytes, options) {
          plain.push(options);
          return { inputMetadata: [] };
        },
      },
    },
    transformers: { AutoTokenizer: { from_pretrained: async () => fixtureTokenizer(allQuestions) } },
    fetchImpl: async (url) => {
      if (String(url).endsWith("decision_config.json")) return responseFor({});
      if (String(url).endsWith("joint_config.json")) return responseFor(defaultJoint());
      return {
        ok: true,
        status: 200,
        arrayBuffer: async () => Uint8Array.from([0, 1, 2]).buffer,
      };
    },
    device: "wasm",
  });
  assert.equal(plain.length, 1);
  assert.equal(plain[0].externalData, undefined);
});

test("logits with the wrong shape are rejected", async () => {
  const caseEntry = fixture.cases[0];
  const item = caseEntry.questions[0];
  const run = async (build) => {
    const { decider } = await makeDecider({
      items: [item],
      session: {
        inputMetadata: graphMetadata(),
        run: async () => build(),
        release: async () => {},
      },
    });
    const outcome = await decider.decide(caseEntry.state, [item.question]).then(
      (value) => ({ value }), (error) => ({ error }));
    await decider.dispose();
    return outcome;
  };
  assert.match(String((await run(() => ({
    logits: new Tensor("float32", new Float32Array(2), [1, 2]),
  }))).error), /invalid logits shape \[1,2\]/);
  assert.match(String((await run(() => ({
    logits: new Tensor("float32", new Float32Array(255), [2, 1, 255]),
  }))).error), /invalid logits shape \[2,1,255\]/);
  assert.match(String((await run(() => ({
    logits: new Tensor("float32", new Float32Array(255), [1, 2, 255]),
  }))).error), /invalid logits shape \[1,2,255\]/);
  assert.match(String((await run(() => ({
    logits: new Tensor("float32", new Float32Array(4), [9, 9]),
  }))).error), /invalid logits shape \[9,9\]/);
  assert.match(String((await run(() => ({
    logits: new Tensor("float32", new Float32Array(2), [1, 1, 2]),
  }))).error), /readout returned 2 rows for 3 options/);
  assert.match(String((await run(() => ({ logits: null }))).error),
    /invalid logits shape \[undefined\]/);
  const fallback = await run(() => ({
    readout: new Tensor("float32", Float32Array.from(item.logits), [1, 1, item.logits.length]),
  }));
  assert.equal(fallback.error, undefined);
  assert.equal(fallback.value.answers[0].choice, item.answer.choice);
});

test("decide calls are serialized and dispose is defensive", async () => {
  const caseEntry = fixture.cases[0];
  const item = caseEntry.questions[0];
  let active = 0;
  let maxActive = 0;
  const session = {
    inputMetadata: graphMetadata(),
    async run() {
      active += 1;
      maxActive = Math.max(maxActive, active);
      await new Promise((done) => setTimeout(done, 5));
      active -= 1;
      return {
        logits: new Tensor("float32", Float32Array.from(item.logits), [1, 1, item.logits.length]),
      };
    },
    async release() {
      throw new Error("release failed");
    },
  };
  const failures = [];
  const restore = setOptionalFailureHook({ enabled: true, listener: (error) => failures.push(error) });
  const { decider } = await makeDecider({ items: [item], session });
  const results = await Promise.all([
    decider.decide(caseEntry.state, [item.question]),
    decider.decide(caseEntry.state, [item.question]),
  ]);
  assert.equal(results.length, 2);
  assert.equal(maxActive, 1, "only one forward runs at a time");
  await decider.dispose();
  await decider.dispose();
  restore();
  assert.equal(failures.length, 2);
  assert.match(String(failures[0]), /release failed/);

  const noRelease = await makeDecider({
    session: { inputMetadata: graphMetadata(), run: async () => ({}) },
  });
  await noRelease.decider.dispose();
});

test("the lazy peers load when they are not injected", async () => {
  const transformersModule = await import("@huggingface/transformers");
  const original = transformersModule.AutoTokenizer.from_pretrained;
  transformersModule.AutoTokenizer.from_pretrained = async () => fixtureTokenizer(allQuestions);
  try {
    const decider = await createPplxDecider({
      device: "wasm",
      sessionFactory: async () => replaySession(fixtureCase("choice3"), {}),
      fetchImpl: async () => missingResponse(),
    });
    assert.equal(decider.info.device, "wasm");
    const caseEntry = fixtureCase("choice3");
    const { answers } = await decider.decide(caseEntry.state, [caseEntry.questions[0].question]);
    assert.equal(answers[0].type, "choice");
    await decider.dispose();
  } finally {
    transformersModule.AutoTokenizer.from_pretrained = original;
  }
});
