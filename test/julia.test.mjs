import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import {
  JULIA_DEFAULT_FILE,
  JULIA_DEFAULT_MODEL,
  JULIA_DEFAULT_REVISION,
  JULIA_DEFAULTS,
  JULIA_MAX_LEN,
  JULIA_MAX_OPTIONS,
  JULIA_MIN_OPTIONS,
  JULIA_QTYPE,
  JULIA_QTYPE_NAMES,
  bufferJuliaBatch,
  createJuliaDecider,
  encodeJuliaQuestions,
  juliaAnswersFromLogits,
  juliaDisplayProbabilities,
  juliaOptionTexts,
  renderJuliaContent,
} from "../src/julia.mjs";
import { softmaxWithTemperature } from "../src/answers.mjs";
import { setOptionalFailureHook } from "../src/util.mjs";
import * as transformersModule from "@huggingface/transformers";

const fixture = JSON.parse(readFileSync(
  fileURLToPath(new URL("./fixtures/julia-protocol.json", import.meta.url)), "utf8"));

const SPECIAL = {
  cls: fixture.specialTokens.cls,
  sep: fixture.specialTokens.sep,
  mask: fixture.specialTokens.mask,
  marker: fixture.specialTokens.marker,
};

function encodeOptions(overrides = {}) {
  return {
    maxLength: fixture.config.maxLength,
    headLength: fixture.config.headLength,
    clsId: SPECIAL.cls,
    sepId: SPECIAL.sep,
    markerId: SPECIAL.mask,
    markerToken: SPECIAL.marker,
    ...overrides,
  };
}

function fixtureEncoder() {
  const map = new Map();
  map.set("", []);
  for (const c of fixture.cases) {
    if (!c.questions) continue;
    for (const q of c.questions) {
      map.set(q.instructionsRendered, q.pieces.head);
      map.set(c.stateRendered, q.pieces.state);
      q.optionTexts.forEach((text, i) => map.set(text, q.pieces.options[i]));
    }
  }
  return (text) => {
    if (!map.has(text)) {
      throw new Error(`unexpected encode() input: ${JSON.stringify(text.slice(0, 80))}`);
    }
    return map.get(text);
  };
}

function fakeTokenizer(encoder, { decode, overrides } = {}) {
  const tok = (text) => ({
    input_ids: { data: BigInt64Array.from(encoder(text), BigInt) },
  });
  const base = {
    mask_token: SPECIAL.marker,
    mask_token_id: SPECIAL.mask,
    cls_token_id: SPECIAL.cls,
    bos_token_id: fixture.specialTokens.bos,
    sep_token_id: SPECIAL.sep,
    eos_token_id: fixture.specialTokens.eos,
  };
  Object.assign(tok, base);
  if (overrides) {
    for (const [key, value] of Object.entries(overrides)) tok[key] = value;
  }
  tok.decode = decode ?? ((ids) => `decoded:${Array.from(ids).join(" ")}`);
  return tok;
}

class Tensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

class DataTensor extends Tensor {
  async getData() {
    return this.data;
  }
}

function fixtureTensor(values, dims, Class = Tensor) {
  return new Class("float32", Float32Array.from(values), dims);
}

function options(overrides = {}) {
  return {
    ort: { Tensor },
    transformers: {
      AutoTokenizer: {
        from_pretrained: async (model, init) => {
          init?.progress_callback?.({});
          return fakeTokenizer(fixtureEncoder());
        },
      },
    },
    device: "wasm",
    fetchImpl: async (url) => {
      throw new Error(`unexpected fetch ${url}`);
    },
    ...overrides,
  };
}

function normalCases() {
  return fixture.cases.filter((c) => c.questions);
}

function encodeCase(c) {
  return encodeJuliaQuestions({
    encode: fixtureEncoder(),
    stateText: c.state,
    questions: c.questionDefs,
    ...encodeOptions(),
  });
}

function assertAnswer(actual, expected, label) {
  assert.equal(actual.type, expected.type, `${label}: type`);
  for (const [key, value] of Object.entries(expected.probabilities)) {
    assert.ok(Math.abs(actual.probabilities[key] - value) <= 1e-4, `${label}: p(${key})`);
  }
  const total = Object.values(actual.probabilities).reduce((sum, value) => sum + value, 0);
  assert.ok(Math.abs(total - 1) <= 1e-9, `${label}: probabilities sum to one`);
  assert.ok(Math.abs(actual.confidence - expected.confidence) <= 1e-4, `${label}: confidence`);
  if (expected.type === "choice") {
    assert.equal(actual.choice, expected.choice, `${label}: choice`);
    assert.equal(actual.index, expected.index, `${label}: index`);
  } else if (expected.type === "noul") {
    assert.ok(Math.abs(actual.noul - expected.noul) <= 1e-4, `${label}: noul`);
  } else {
    assert.equal(actual.level, expected.level, `${label}: level`);
    assert.ok(Math.abs(actual.score - expected.score) <= 1e-4, `${label}: score`);
  }
}

function runSession(logitsPerCall, calls, { Class = Tensor } = {}) {
  let index = 0;
  return {
    run: async (inputs) => {
      calls.push(inputs);
      const values = logitsPerCall[index++];
      return { logits: fixtureTensor(values, [1, values.length], Class) };
    },
    release: async () => {},
  };
}

test("julia constants match the pinned Julia-1 ONNX checkpoint", () => {
  assert.equal(JULIA_DEFAULT_MODEL, "SupersonicLabs/Julia-1-ONNX");
  assert.equal(JULIA_DEFAULT_REVISION, "82a2fadf8fccfccdc5fd4e1009ba8f1a265eb7a8");
  assert.equal(JULIA_DEFAULT_FILE, "model.onnx");
  assert.deepEqual(JULIA_QTYPE, { choice: 0, score: 1, noul: 2 });
  assert.deepEqual(JULIA_QTYPE_NAMES, ["choice", "score", "noul"]);
  assert.equal(JULIA_MIN_OPTIONS, 2);
  assert.equal(JULIA_MAX_OPTIONS, 20);
  assert.equal(JULIA_MAX_LEN, 1024);
  assert.equal(JULIA_DEFAULTS.maxLen, 1024);
  assert.equal(JULIA_DEFAULTS.headLength, 256);
  assert.equal(JULIA_DEFAULTS.padMultiple, 8);
  assert.equal(JULIA_DEFAULTS.optionTokenLimit, 48);
  assert.equal(fixture.model, JULIA_DEFAULT_MODEL);
  assert.equal(fixture.revision, JULIA_DEFAULT_REVISION);
  assert.equal(fixture.file, JULIA_DEFAULT_FILE);
  assert.equal(fixture.config.maxLength, JULIA_MAX_LEN);
});

test("renderJuliaContent mirrors the reference pythonJSON", () => {
  assert.equal(renderJuliaContent(null), "");
  assert.equal(renderJuliaContent(undefined), "");
  assert.equal(renderJuliaContent("  padded ünïcode ✓  "), "  padded ünïcode ✓  ");
  assert.equal(renderJuliaContent(3), "3");
  assert.equal(renderJuliaContent(true), "true");
  assert.equal(renderJuliaContent(["x", null, true, { b: 2, a: 1 }]),
    '["x", null, true, {"b": 2, "a": 1}]');
  assert.equal(renderJuliaContent({ b: 1, a: "ünïcode ✓" }), '{"b": 1, "a": "ünïcode ✓"}');
  assert.equal(renderJuliaContent({ order: { id: 42, refunds: [1, 2], urgent: true } }),
    '{"order": {"id": 42, "refunds": [1, 2], "urgent": true}}');
  const unicode = fixture.cases.find((c) => c.name === "unicode-object-state");
  assert.equal(renderJuliaContent(unicode.state), unicode.stateRendered);
});

test("juliaOptionTexts defaults noul to no/yes and keeps caller order", () => {
  assert.deepEqual(juliaOptionTexts({ type: "noul" }), ["no", "yes"]);
  assert.deepEqual(juliaOptionTexts({ type: "noul", options: [] }), ["no", "yes"]);
  assert.deepEqual(juliaOptionTexts({ type: "noul", options: ["false", "true"] }),
    ["false", "true"]);
  assert.deepEqual(juliaOptionTexts({ type: "choice", options: [1, 2, 3] }),
    ["1", "2", "3"]);
  assert.deepEqual(juliaOptionTexts({ type: "score" }), []);
});

test("encodeJuliaQuestions reproduces the fixture layout", () => {
  for (const c of normalCases()) {
    const record = encodeCase(c);
    assert.equal(record.rows.length, c.questions.length, `${c.name}: row count`);
    assert.equal(record.length, Math.max(...c.questions.map((q) => q.ids.length)),
      `${c.name}: longest real length`);
    assert.equal(record.paddedLength % fixture.config.padMultiple, 0,
      `${c.name}: padded length is a multiple`);
    assert.equal(record.paddedLength, Math.ceil(record.length / 8) * 8,
      `${c.name}: padded length`);
    assert.equal(record.truncated, false, `${c.name}: never truncated`);
    record.rows.forEach((row, i) => {
      const ref = c.questions[i];
      assert.equal(row.type, ref.type, `${c.name}[${i}]: type`);
      assert.equal(row.qtype, ref.qtype, `${c.name}[${i}]: qtype`);
      assert.equal(row.headText, ref.instructionsRendered, `${c.name}[${i}]: head text`);
      assert.deepEqual(row.headIds, ref.pieces.head, `${c.name}[${i}]: head ids`);
      assert.deepEqual(row.optionTexts, ref.optionTexts, `${c.name}[${i}]: option texts`);
      assert.deepEqual(row.optionIds, ref.pieces.options, `${c.name}[${i}]: option ids`);
      assert.equal(row.state, c.stateRendered, `${c.name}[${i}]: rendered state`);
      assert.equal(row.stateText, c.stateRendered, `${c.name}[${i}]: encoded state text`);
      assert.deepEqual(row.stateIds, ref.pieces.state, `${c.name}[${i}]: state ids`);
      assert.deepEqual(row.ids, ref.ids, `${c.name}[${i}]: ids`);
      assert.deepEqual(row.markers, ref.markers, `${c.name}[${i}]: markers`);
      assert.deepEqual(row.options, c.questionDefs[i].options
        ?? (c.questionDefs[i].type === "noul" ? ["no", "yes"] : []),
      `${c.name}[${i}]: caller options`);
    });
  }
});

test("encodeJuliaQuestions validates its arguments", () => {
  const question = [{ type: "choice", instructions: "Pick one", options: ["a", "b"] }];
  const base = { encode: () => [1], stateText: "", questions: question, ...encodeOptions() };
  assert.throws(() => encodeJuliaQuestions({ ...base, encode: null }),
    /encode must be a function/);
  assert.throws(() => encodeJuliaQuestions({ ...base, maxLength: 0 }),
    /maxLength must be a positive integer/);
  assert.throws(() => encodeJuliaQuestions({ ...base, headLength: 0 }),
    /headLength must be a positive integer/);
  assert.throws(() => encodeJuliaQuestions({ ...base, padMultiple: 0 }),
    /padMultiple must be a positive integer/);
  assert.throws(() => encodeJuliaQuestions({ ...base, questions: [] }),
    /questions must be a non-empty array/);
  assert.throws(() => encodeJuliaQuestions({
    ...base, questions: [{ type: "bogus", instructions: "x", options: ["a", "b"] }],
  }), /type must be one of choice\|score\|noul/);
  assert.throws(() => encodeJuliaQuestions({
    ...base, questions: [{ type: "choice", instructions: "   ", options: ["a", "b"] }],
  }), /instructions is required/);
  assert.throws(() => encodeJuliaQuestions({
    ...base, questions: [{ type: "choice", options: ["a", "b"] }],
  }), /instructions is required/);
  assert.throws(() => encodeJuliaQuestions({
    ...base, questions: [{ type: "noul", instructions: "x", options: ["only"] }],
  }), /noul takes exactly 2 options/);
  assert.throws(() => encodeJuliaQuestions({
    ...base, questions: [{ type: "choice", instructions: "x", options: ["only"] }],
  }), /supports 2-20/);
  assert.throws(() => encodeJuliaQuestions({
    ...base,
    questions: [{ type: "choice", instructions: "x", options: ["a", "", "b"] }],
  }), /empty option/);
});

test("encodeJuliaQuestions refuses a 21-option question", () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "twenty-one-option-refusal");
  assert.equal(c.expectedError, "RangeError");
  assert.equal(c.questionDefs[0].options.length, 21);
  assert.throws(() => encodeCase(c), RangeError);
});

test("encodeJuliaQuestions refuses an over-long state", () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "overlong-refusal");
  assert.equal(c.expectedError, "RangeError");
  assert.throws(() => encodeJuliaQuestions({
    encode: (text) => new Array(Math.max(1, text.length)).fill(5),
    stateText: c.state,
    questions: c.questionDefs,
    ...encodeOptions(),
  }), RangeError);
});

test("encodeJuliaQuestions refuses an option past the 48-token contract", () => {
  assert.throws(() => encodeJuliaQuestions({
    encode: (text) => (text.startsWith(" ") ? new Array(49).fill(2) : [1]),
    stateText: "",
    questions: [{ type: "choice", instructions: "Pick", options: ["a", "b"] }],
    ...encodeOptions({ markerToken: "<mask>" }),
  }), /48-token option limit/);
});

test("encodeJuliaQuestions refuses a lossless head-budget overflow", () => {
  assert.throws(() => encodeJuliaQuestions({
    encode: (text) => (text.startsWith(" ") ? new Array(48).fill(2) : [1]),
    stateText: "",
    questions: [{
      type: "choice",
      instructions: "Pick",
      options: ["a", "b", "c", "d", "e"],
    }],
    ...encodeOptions(),
  }), /lossless head budget/);
});

test("encodeJuliaQuestions refuses a sequence that leaves no state room", () => {
  assert.throws(() => encodeJuliaQuestions({
    encode: () => [1],
    stateText: "",
    questions: [{ type: "choice", instructions: "Pick", options: ["a", "b"] }],
    ...encodeOptions({ maxLength: 9 }),
  }), /before the state, above max_length=9/);
});

test("encodeJuliaQuestions refuses a state that does not fit", () => {
  assert.throws(() => encodeJuliaQuestions({
    encode: (text) => (text === "state" ? new Array(100).fill(2) : [1]),
    stateText: "state",
    questions: [{ type: "choice", instructions: "Pick", options: ["a", "b"] }],
    ...encodeOptions({ maxLength: 40 }),
  }), /state needs 100 tokens/);
});

test("encodeJuliaQuestions swaps the reserved marker for a space", () => {
  const record = encodeJuliaQuestions({
    encode: (text) => [...text].map((character) => character.charCodeAt(0)),
    stateText: "a<mask>b",
    questions: [{ type: "choice", instructions: "pick <mask> now", options: ["x<mask>y", "z"] }],
    ...encodeOptions({ markerToken: "<mask>", clsId: 1, sepId: 2, markerId: 3 }),
  });
  assert.equal(record.rows[0].headText, "choice question: pick   now");
  assert.equal(record.rows[0].optionTexts[0], " x y");
  assert.equal(record.rows[0].stateText, "a b");
});

test("bufferJuliaBatch pads with zero ids and a boolean marker mask", () => {
  for (const c of normalCases()) {
    const rows = encodeCase(c).rows;
    const batch = bufferJuliaBatch(rows);
    const longest = Math.max(...rows.map((row) => row.ids.length));
    const L = Math.ceil(longest / 8) * 8;
    const K = Math.max(...rows.map((row) => row.markers.length));
    assert.equal(batch.B, rows.length, `${c.name}: B`);
    assert.equal(batch.L, L, `${c.name}: L`);
    assert.equal(batch.K, K, `${c.name}: K`);
    assert.equal(batch.length, longest, `${c.name}: real length`);
    assert.deepEqual(batch.counts, rows.map((row) => row.markers.length),
      `${c.name}: marker counts`);
    const ids = [];
    const attention = [];
    const positions = [];
    const mask = [];
    for (const row of rows) {
      ids.push(...row.ids, ...new Array(L - row.ids.length).fill(0));
      attention.push(...new Array(row.ids.length).fill(1), ...new Array(L - row.ids.length).fill(0));
      positions.push(...row.markers, ...new Array(K - row.markers.length).fill(0));
      mask.push(...new Array(row.markers.length).fill(1), ...new Array(K - row.markers.length).fill(0));
    }
    assert.deepEqual(Array.from(batch.ids, Number), ids, `${c.name}: ids`);
    assert.deepEqual(Array.from(batch.attentionMask, Number), attention, `${c.name}: attention`);
    assert.deepEqual(Array.from(batch.markerPos, Number), positions, `${c.name}: marker pos`);
    assert.deepEqual(Array.from(batch.markerMask), mask, `${c.name}: marker mask`);
    assert.deepEqual(Array.from(batch.qtype, Number), rows.map((row) => row.qtype),
      `${c.name}: qtype`);
  }
});

test("bufferJuliaBatch validates its arguments", () => {
  const row = { ids: [1, 2], markers: [0], qtype: 0 };
  assert.throws(() => bufferJuliaBatch([]), /cannot buffer an empty batch/);
  assert.throws(() => bufferJuliaBatch([row], { padMultiple: 0 }),
    /padMultiple must be a positive integer/);
  assert.throws(() => bufferJuliaBatch([{ ids: [1], markers: [], qtype: 0 }]),
    /needs at least one marker/);
  assert.throws(() => bufferJuliaBatch([{ ids: [1], qtype: 0 }]),
    /needs at least one marker/);
  const batch = bufferJuliaBatch([row], { padMultiple: 4 });
  assert.equal(batch.L, 4);
  assert.deepEqual(Array.from(batch.ids, Number), [1, 2, 0, 0]);
});

test("juliaAnswersFromLogits decodes the fixture answers", () => {
  for (const c of normalCases()) {
    c.questions.forEach((q, i) => {
      const [answer] = juliaAnswersFromLogits({
        logits: [q.logits],
        questions: [c.questionDefs[i]],
      });
      assertAnswer(answer, q.answer, `${c.name}[${i}]`);
    });
  }
});

test("juliaAnswersFromLogits keeps the raw distribution for a confident winner", () => {
  const [answer] = juliaAnswersFromLogits({
    logits: [[20, 0]],
    questions: [{ type: "choice", instructions: "Pick", options: ["a", "b"] }],
  });
  assert.equal(answer.choice, "a");
  assert.ok(answer.probabilities.a < 1);
  assert.ok(answer.probabilities.a > 0.999999);
  assert.ok(answer.probabilities.b > 0);
  assert.ok(answer.probabilities.b < 1e-6);
  assert.ok(answer.confidence < 1);
});

test("juliaDisplayProbabilities reproduces the reference display transform", () => {
  assert.deepEqual(juliaDisplayProbabilities([0.96, 0.03, 0.01]), [1, 0, 0]);
  assert.deepEqual(juliaDisplayProbabilities([0.956, 0.044]), [1, 0]);
  assert.deepEqual(juliaDisplayProbabilities([0.955, 0.045]), [0.955, 0.045]);
  assert.deepEqual(juliaDisplayProbabilities([0.954, 0.046]), [0.954, 0.046]);
  assert.deepEqual(juliaDisplayProbabilities([0.6, 0.391, 0.009]),
    [0.6 / 0.991, 0.391 / 0.991, 0]);
  assert.deepEqual(juliaDisplayProbabilities([0.5, 0.4, 0.1]), [0.5, 0.4, 0.1]);
  for (const c of normalCases()) {
    c.questions.forEach((q, i) => {
      const raw = softmaxWithTemperature(q.logits, 1);
      const display = juliaDisplayProbabilities(raw);
      q.displayProbabilities.forEach((value, j) =>
        assert.ok(Math.abs(display[j] - value) <= 1e-6, `${c.name}[${i}] display[${j}]`));
    });
  }
});

test("juliaAnswersFromLogits validates rows and question counts", () => {
  const questions = [{ type: "choice", instructions: "Pick", options: ["a", "b"] }];
  assert.throws(() => juliaAnswersFromLogits({ logits: null, questions }),
    /logits must be an array/);
  assert.throws(() => juliaAnswersFromLogits({ logits: [], questions: [] }),
    /questions must be a non-empty array/);
  assert.throws(() => juliaAnswersFromLogits({ logits: [[0, 0]], questions: [...questions, ...questions] }),
    /got 1 logit rows for 2 questions/);
  assert.throws(() => juliaAnswersFromLogits({ logits: [null], questions }),
    /has no logit row/);
  assert.throws(() => juliaAnswersFromLogits({ logits: [undefined], questions }),
    /has no logit row/);
  assert.throws(() => juliaAnswersFromLogits({ logits: [5], questions }),
    /has no logit row/);
  assert.throws(() => juliaAnswersFromLogits({ logits: [[0]], questions }),
    /has 1 logits for 2 options/);
  assert.throws(() => juliaAnswersFromLogits({
    logits: [[0, 0]],
    questions: [{ type: "choice", instructions: "Pick", options: new Array(21).fill("x") }],
  }), RangeError);
});

test("createJuliaDecider replays the fixture one forward per question", async () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "mixed-choice-noul-score");
  const calls = [];
  const opens = [];
  const logits = c.questions.map((q) => q.logits);
  const decider = await createJuliaDecider(options({
    sessionFactory: async (url, sessionOptions) => {
      opens.push({ url, options: sessionOptions });
      return runSession(logits, calls);
    },
  }));
  assert.deepEqual(decider.info, {
    family: "julia",
    model: JULIA_DEFAULT_MODEL,
    revision: JULIA_DEFAULT_REVISION,
    device: "wasm",
    maxLen: fixture.config.maxLength,
  });
  assert.equal(opens.length, 1);
  assert.deepEqual(opens[0].options.executionProviders, ["wasm"]);
  assert.match(opens[0].url, /\/resolve\/82a2fadf[^/]*\/model\.onnx$/);

  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(calls.length, c.questions.length);
  c.questions.forEach((q, i) => {
    const row = encodeCase(c).rows[i];
    const L = Math.ceil(row.ids.length / 8) * 8;
    assert.deepEqual(calls[i].input_ids.dims, [1, L], `call ${i}: input dims`);
    assert.equal(calls[i].input_ids.type, "int64", `call ${i}: input type`);
    assert.deepEqual(Array.from(calls[i].input_ids.data, Number), [
      ...row.ids, ...new Array(L - row.ids.length).fill(0),
    ], `call ${i}: input ids`);
    assert.deepEqual(calls[i].attention_mask.dims, [1, L], `call ${i}: attention dims`);
    assert.deepEqual(Array.from(calls[i].attention_mask.data, Number), [
      ...new Array(row.ids.length).fill(1), ...new Array(L - row.ids.length).fill(0),
    ], `call ${i}: attention`);
    assert.equal(calls[i].marker_mask.type, "bool", `call ${i}: marker mask type`);
    assert.deepEqual(calls[i].marker_pos.dims, [1, row.markers.length], `call ${i}: marker dims`);
    assert.deepEqual(Array.from(calls[i].marker_pos.data, Number), row.markers,
      `call ${i}: marker pos`);
    assert.deepEqual(Array.from(calls[i].marker_mask.data), new Array(row.markers.length).fill(1),
      `call ${i}: marker mask`);
    assert.deepEqual(Array.from(calls[i].qtype.data, Number), [q.qtype], `call ${i}: qtype`);
  });
  assert.equal(result.truncated, false);
  assert.equal(result.length, Math.max(...c.questions.map((q) => q.ids.length)));
  assert.equal(result.prompts.length, 1);
  assert.equal(result.prompts[0], `decoded:${c.questions[0].ids.join(" ")}`);
  assert.ok(result.timings.totalMs >= 0 && result.timings.runMs >= 0);
  result.answers.forEach((answer, i) => assertAnswer(answer, c.questions[i].answer, `replay[${i}]`));
  await decider.dispose();
});

test("createJuliaDecider reads logits through getData", async () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "two-option-choice");
  const calls = [];
  const decider = await createJuliaDecider(options({
    sessionFactory: async () => runSession([c.questions[0].logits], calls, { Class: DataTensor }),
  }));
  const result = await decider.decide(c.state, c.questionDefs);
  assertAnswer(result.answers[0], c.questions[0].answer, "getData");
  await decider.dispose();
});

test("createJuliaDecider falls back from webgpu to wasm once", async () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "two-option-choice");
  const providers = [];
  const progress = [];
  const calls = [];
  const decider = await createJuliaDecider(options({
    device: "webgpu",
    onProgress: (event) => progress.push(event),
    sessionFactory: async (url, sessionOptions) => {
      providers.push(sessionOptions.executionProviders);
      if (providers.length === 1) throw new Error("no gpu adapter");
      return runSession([c.questions[0].logits], calls);
    },
  }));
  assert.deepEqual(providers, [["webgpu", "wasm"], ["wasm"]]);
  assert.equal(decider.info.device, "wasm");
  assert.match(progress[0].phase, /retrying on wasm/);
  await decider.decide(c.state, c.questionDefs);
  await decider.dispose();

  const autoProviders = [];
  const auto = await createJuliaDecider(options({
    device: "auto",
    scope: { navigator: { gpu: {} } },
    sessionFactory: async (url, sessionOptions) => {
      autoProviders.push(sessionOptions.executionProviders);
      return runSession([c.questions[0].logits], []);
    },
  }));
  assert.deepEqual(autoProviders, [["webgpu", "wasm"]]);
  assert.equal(auto.info.device, "webgpu");
  await auto.dispose();

  const wasmScope = await createJuliaDecider(options({
    device: "auto",
    scope: null,
    sessionFactory: async () => runSession([c.questions[0].logits], []),
  }));
  assert.equal(wasmScope.info.device, "wasm");
  await wasmScope.dispose();

  const silent = await createJuliaDecider(options({
    device: "webgpu",
    onProgress: () => {},
    sessionFactory: async (url, sessionOptions) => {
      if (sessionOptions.executionProviders[0] === "webgpu") throw { code: 1 };
      return runSession([c.questions[0].logits], []);
    },
  }));
  assert.equal(silent.info.device, "wasm");
  await silent.dispose();

  const bare = await createJuliaDecider(options({
    device: "webgpu",
    sessionFactory: async (url, sessionOptions) => {
      if (sessionOptions.executionProviders[0] === "webgpu") throw undefined;
      return runSession([c.questions[0].logits], []);
    },
  }));
  assert.equal(bare.info.device, "wasm");
  await bare.dispose();

  await assert.rejects(
    createJuliaDecider(options({
      device: "wasm",
      sessionFactory: async () => {
        throw new Error("no wasm");
      },
    })),
    /no wasm/);
});

test("createJuliaDecider rejects invalid graph output shapes", async () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "two-option-choice");
  const runWith = (out) => createJuliaDecider(options({
    sessionFactory: async () => ({ run: async () => out, release: async () => {} }),
  }));
  const logits = fixtureTensor([0, 0], [1, 2]);
  const badDims = await runWith({ logits: fixtureTensor([0, 0, 0], [2, 3]) });
  await assert.rejects(badDims.decide(c.state, c.questionDefs), /invalid logits shape \[2,3\]/);
  const noDims = await runWith({ logits: { data: [], dims: undefined } });
  await assert.rejects(noDims.decide(c.state, c.questionDefs), /invalid logits shape \[undefined\]/);
  const missing = await runWith({});
  await assert.rejects(missing.decide(c.state, c.questionDefs), /did not return logits/);
  const fallback = await runWith({ scores: logits });
  assert.equal((await fallback.decide(c.state, c.questionDefs)).answers.length, 1);
});

test("createJuliaDecider validates tokenizer special tokens", async () => {
  const tokenizerFor = (overrides) => ({
    AutoTokenizer: {
      from_pretrained: async () => fakeTokenizer(fixtureEncoder(), { overrides }),
    },
  });
  await assert.rejects(
    createJuliaDecider(options({ transformers: tokenizerFor({ mask_token_id: undefined }) })),
    /tokenizer has no mask token/);
  await assert.rejects(
    createJuliaDecider(options({ transformers: tokenizerFor({ sep_token_id: undefined }) })),
    /tokenizer has no sep token/);
  await assert.rejects(
    createJuliaDecider(options({
      transformers: tokenizerFor({ cls_token_id: undefined, bos_token_id: undefined }),
    })),
    /tokenizer has no cls\/bos token/);

  const c = fixture.cases.find((caseFixture) => caseFixture.name === "two-option-choice");
  const calls = [];
  const defaultMarker = await createJuliaDecider(options({
    transformers: tokenizerFor({ mask_token: undefined }),
    sessionFactory: async () => runSession([c.questions[0].logits], calls),
  }));
  assert.equal(defaultMarker.info.family, "julia");
  await defaultMarker.decide(c.state, c.questionDefs);
  await defaultMarker.dispose();
});

test("createJuliaDecider uses the bos fallback for cls", async () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "two-option-choice");
  const calls = [];
  const decider = await createJuliaDecider(options({
    transformers: {
      AutoTokenizer: {
        from_pretrained: async () => fakeTokenizer(fixtureEncoder(), {
          overrides: { cls_token_id: undefined },
        }),
      },
    },
    sessionFactory: async () => runSession([c.questions[0].logits], calls),
  }));
  assert.equal((await decider.decide(c.state, c.questionDefs)).answers.length, 1);
  await decider.dispose();
});

test("createJuliaDecider pins maxLen and refuses too small a window", async () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "two-option-choice");
  const zero = await createJuliaDecider(options({
    maxLen: 0,
    sessionFactory: async () => runSession([c.questions[0].logits], []),
  }));
  assert.equal(zero.info.maxLen, JULIA_MAX_LEN);
  await zero.dispose();

  const custom = await createJuliaDecider(options({
    maxLen: 512,
    sessionFactory: async () => runSession([c.questions[0].logits], []),
  }));
  assert.equal(custom.info.maxLen, 512);
  await custom.dispose();

  await assert.rejects(
    createJuliaDecider(options({ maxLen: 100 })),
    /headLength leaves no context/);
});

test("createJuliaDecider sets wasmPaths and reports a broken env", async () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "two-option-choice");
  const ort = { Tensor, env: { wasm: {} } };
  const decider = await createJuliaDecider(options({
    ort,
    wasmPaths: "custom/",
    sessionFactory: async () => runSession([c.questions[0].logits], []),
  }));
  assert.equal(ort.env.wasm.wasmPaths, "custom/");
  await decider.dispose();

  const seen = [];
  const restore = setOptionalFailureHook({ listener: (error) => seen.push(error) });
  try {
    const broken = await createJuliaDecider(options({
      ort: { Tensor, env: {} },
      wasmPaths: "custom/",
      sessionFactory: async () => runSession([c.questions[0].logits], []),
    }));
    assert.equal(broken.info.family, "julia");
    assert.equal(seen.length, 1);
    await broken.dispose();
  } finally {
    restore();
  }
});

test("createJuliaDecider dispose swallows release errors", async () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "two-option-choice");
  const session = runSession([c.questions[0].logits], []);
  session.release = async () => {
    throw new Error("release failed");
  };
  const decider = await createJuliaDecider(options({ sessionFactory: async () => session }));
  const seen = [];
  const restore = setOptionalFailureHook({ listener: (error) => seen.push(error) });
  try {
    await decider.dispose();
  } finally {
    restore();
  }
  assert.equal(seen.length, 1);
  assert.match(seen[0].message, /release failed/);

  const noRelease = await createJuliaDecider(options({
    sessionFactory: async () => ({ run: async () => ({}) }),
  }));
  await noRelease.dispose();
});

test("createJuliaDecider serializes concurrent decide calls", async () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "mixed-choice-noul-score");
  let active = 0;
  let maxActive = 0;
  let index = 0;
  const session = {
    run: async () => {
      active++;
      maxActive = Math.max(maxActive, active);
      await new Promise((resolve) => setTimeout(resolve, 5));
      active--;
      const q = c.questions[index++ % c.questions.length];
      return { logits: fixtureTensor(q.logits, [1, q.logits.length]) };
    },
    release: async () => {},
  };
  const decider = await createJuliaDecider(options({ sessionFactory: async () => session }));
  const [first, second] = await Promise.all([
    decider.decide(c.state, c.questionDefs),
    decider.decide(c.state, c.questionDefs),
  ]);
  assert.equal(maxActive, 1);
  assert.equal(first.answers.length, c.questionDefs.length);
  assert.equal(second.answers.length, c.questionDefs.length);
  await decider.dispose();
});

test("createJuliaDecider uses the default session factory and external data", async () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "two-option-choice");
  const opens = [];
  const external = new Uint8Array([5, 6]);
  const model = new Uint8Array([1, 2, 3, 4]);
  const ort = {
    Tensor,
    env: { wasm: {} },
    InferenceSession: {
      create: async (bytes, sessionOptions) => {
        opens.push({ bytes, options: sessionOptions });
        return runSession([c.questions[0].logits], []);
      },
    },
  };
  const fetchImpl = async (url, init = {}) => {
    const target = String(url);
    if (init.method === "HEAD" && target.endsWith(".onnx.data")) {
      return { ok: true, status: 200 };
    }
    if (init.method === "HEAD") return { ok: false, status: 404 };
    if (target.endsWith(".onnx.data")) {
      return { ok: true, arrayBuffer: async () => external.buffer };
    }
    if (target.endsWith(".onnx")) {
      return { ok: true, arrayBuffer: async () => model.buffer };
    }
    throw new Error(`unexpected fetch ${target}`);
  };
  const decider = await createJuliaDecider(options({ ort, fetchImpl, onProgress: () => {} }));
  assert.equal(opens.length, 1);
  assert.deepEqual(Array.from(opens[0].bytes), [1, 2, 3, 4]);
  assert.deepEqual(opens[0].options.executionProviders, ["wasm"]);
  assert.equal(opens[0].options.externalData.length, 1);
  assert.equal(opens[0].options.externalData[0].path, "model.onnx.data");
  assert.deepEqual(Array.from(opens[0].options.externalData[0].data), [5, 6]);
  assertAnswer((await decider.decide(c.state, c.questionDefs)).answers[0],
    c.questions[0].answer, "default factory");
  await decider.dispose();

  const noExternalOpens = [];
  const noExternal = await createJuliaDecider(options({
    ort: {
      ...ort,
      InferenceSession: {
        create: async (bytes, sessionOptions) => {
          noExternalOpens.push({ bytes, options: sessionOptions });
          return runSession([c.questions[0].logits], []);
        },
      },
    },
    fetchImpl: async (url, init = {}) => {
      if (init.method === "HEAD") return { ok: false, status: 404 };
      if (String(url).endsWith(".onnx")) {
        return { ok: true, arrayBuffer: async () => model.buffer };
      }
      return { ok: false, status: 404 };
    },
  }));
  assert.equal(noExternalOpens[0].options.externalData, undefined);
  await noExternal.dispose();
});

test("createJuliaDecider joins ids when decode throws", async () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "two-option-choice");
  const decider = await createJuliaDecider(options({
    transformers: {
      AutoTokenizer: {
        from_pretrained: async () => fakeTokenizer(fixtureEncoder(), {
          decode: () => {
            throw new Error("no decode");
          },
        }),
      },
    },
    sessionFactory: async () => runSession([c.questions[0].logits], []),
  }));
  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(result.prompts[0], c.questions[0].ids.join(" "));
  await decider.dispose();
});

test("createJuliaDecider renders a null state as empty", async () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "two-option-choice");
  const calls = [];
  const decider = await createJuliaDecider(options({
    sessionFactory: async () => runSession([c.questions[0].logits], calls),
  }));
  const result = await decider.decide(null, c.questionDefs);
  assert.equal(result.answers.length, 1);
  const attention = Array.from(calls[0].attention_mask.data, Number);
  const real = attention.lastIndexOf(1) + 1;
  assert.deepEqual(attention, [
    ...new Array(real).fill(1),
    ...new Array(attention.length - real).fill(0),
  ]);
  await decider.dispose();
});

test("createJuliaDecider lazily imports the optional runtimes", async () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.name === "two-option-choice");
  const ortDecider = await createJuliaDecider({
    transformers: {
      AutoTokenizer: { from_pretrained: async () => fakeTokenizer(fixtureEncoder()) },
    },
    device: "wasm",
    sessionFactory: async () => runSession([c.questions[0].logits], []),
  });
  assert.equal((await ortDecider.decide(c.state, c.questionDefs)).answers.length, 1);
  await ortDecider.dispose();

  const original = transformersModule.AutoTokenizer.from_pretrained;
  transformersModule.AutoTokenizer.from_pretrained = async () => fakeTokenizer(fixtureEncoder());
  try {
    const tfDecider = await createJuliaDecider({
      ort: { Tensor },
      device: "wasm",
      sessionFactory: async () => runSession([c.questions[0].logits], []),
    });
    assert.equal((await tfDecider.decide(c.state, c.questionDefs)).answers.length, 1);
    await tfDecider.dispose();
  } finally {
    transformersModule.AutoTokenizer.from_pretrained = original;
  }
});
