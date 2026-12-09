import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import {
  DINAH_ALT_FILE,
  DINAH_DEFAULT_FILE,
  DINAH_DEFAULT_MODEL,
  DINAH_DEFAULT_REVISION,
  DINAH_DEFAULTS,
  DINAH_NOUL_DESCRIPTIONS,
  DINAH_PLATT,
  DINAH_QTYPE,
  DINAH_QTYPE_NAMES,
  DINAH_TEMPERATURE,
  createDinahDecider,
  dinahAnswersFromLogits,
  dinahConfidence,
  dinahTemperature,
  encodeDinahQuestions,
  packDinahBatch,
  renderDinahContent,
} from "../src/dinah.mjs";
import { normalizeQuestions } from "../src/questions.mjs";
import { setOptionalFailureHook } from "../src/util.mjs";
import * as transformersModule from "@huggingface/transformers";

const fixture = JSON.parse(readFileSync(
  fileURLToPath(new URL("./fixtures/dinah-protocol.json", import.meta.url)), "utf8"));

const TOKEN_IDS = {
  "[CLS]": fixture.specialTokens.cls,
  "[SEP]": fixture.specialTokens.sep,
  "[PAD]": fixture.specialTokens.pad,
  "[OPT]": fixture.specialTokens.opt,
};

function fixtureEncoder() {
  const map = new Map();
  for (const c of fixture.cases) {
    if (!c.questions) continue;
    for (const q of c.questions) {
      map.set(q.instructionsRendered, q.pieces.instructions);
      map.set(c.stateRendered, q.pieces.state);
      q.optionContents.forEach((text, i) => map.set(text, q.pieces.options[i]));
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
  tok.convert_tokens_to_ids = (token) => {
    if (overrides && Object.prototype.hasOwnProperty.call(overrides, token)) {
      return overrides[token];
    }
    return TOKEN_IDS[token];
  };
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

function dinahConfigJson(overrides = {}) {
  return {
    dinah: {
      opt_token: fixture.config.optToken,
      opt_token_id: fixture.config.optTokenId,
      question_types: fixture.config.questionTypes,
      max_length: fixture.config.maxLength,
      pad_multiple: fixture.config.padMultiple,
      calibration: {
        temperature: fixture.config.temperature,
        platt: fixture.config.platt,
      },
      ...overrides,
    },
  };
}

function configFetch(config) {
  return async (url) => {
    if (String(url).endsWith("config.json")) {
      return { ok: true, json: async () => config };
    }
    throw new Error(`unexpected fetch ${url}`);
  };
}

function baseOptions(overrides = {}) {
  return {
    ort: { Tensor },
    transformers: {
      AutoTokenizer: {
        from_pretrained: async (model, options) => {
          options?.progress_callback?.({});
          return fakeTokenizer(fixtureEncoder());
        },
      },
    },
    device: "wasm",
    fetchImpl: configFetch(dinahConfigJson()),
    ...overrides,
  };
}

function normalized(caseFixture) {
  return normalizeQuestions(caseFixture.questionDefs);
}

function encodeCase(caseFixture, overrides = {}) {
  return encodeDinahQuestions({
    encode: fixtureEncoder(),
    stateText: caseFixture.stateRendered,
    questions: normalized(caseFixture),
    maxLength: fixture.config.maxLength,
    padMultiple: fixture.config.padMultiple,
    clsId: fixture.specialTokens.cls,
    sepId: fixture.specialTokens.sep,
    optId: fixture.specialTokens.opt,
    ...overrides,
  });
}

function fixtureTensor(values, dims) {
  return new Tensor("float32", Float32Array.from(values), dims);
}

function fixtureBatchSession(caseFixture, calls) {
  return {
    run: async (inputs) => {
      calls.push(inputs);
      const rows = caseFixture.batch.logits;
      return {
        logits: fixtureTensor(rows.flat(), [rows.length, caseFixture.batch.n]),
        conf_logit: fixtureTensor(caseFixture.batch.confLogit, [rows.length]),
      };
    },
    release: async () => {},
  };
}

function perQuestionSession(caseFixture, calls) {
  let offset = 0;
  return {
    run: async (inputs) => {
      calls.push(inputs);
      const B = inputs.qtype.dims[0];
      const n = inputs.opt_mask.dims[1];
      const rows = [];
      const conf = [];
      for (let i = 0; i < B; i++) {
        const q = caseFixture.questions[offset + i];
        rows.push(Array.from({ length: n }, (_, j) => q.logits[j] ?? 0));
        conf.push(q.confLogit);
      }
      offset += B;
      return {
        logits: fixtureTensor(rows.flat(), [B, n]),
        conf_logit: fixtureTensor(conf, [B]),
      };
    },
    release: async () => {},
  };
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

test("dinah constants match the pinned Dinah-1 checkpoint", () => {
  assert.equal(DINAH_DEFAULT_MODEL, "Lukitaduarte/dinah-1");
  assert.equal(DINAH_DEFAULT_REVISION, "b518a5e773597a00b13cfdae928ca1fd65c208f1");
  assert.equal(DINAH_DEFAULT_FILE, "onnx/model_int8.onnx");
  assert.equal(DINAH_ALT_FILE, "onnx/model_8bit.onnx");
  assert.deepEqual(DINAH_QTYPE, { noul: 0, choice: 1, score: 2 });
  assert.deepEqual(DINAH_QTYPE_NAMES, ["noul", "choice", "score"]);
  assert.deepEqual(DINAH_TEMPERATURE, fixture.config.temperature);
  assert.deepEqual(DINAH_PLATT, [0.7, -0.1]);
  assert.equal(DINAH_DEFAULTS.maxLen, 8192);
  assert.equal(DINAH_DEFAULTS.padMultiple, 64);
  assert.equal(DINAH_DEFAULTS.batchSize, 16);
  assert.equal(DINAH_DEFAULTS.optTokenId, fixture.specialTokens.opt);
  assert.equal(DINAH_NOUL_DESCRIPTIONS.no, "The statement above is false.");
  assert.equal(DINAH_NOUL_DESCRIPTIONS.false, "The statement above is false.");
  assert.equal(DINAH_NOUL_DESCRIPTIONS.yes, null);
  assert.equal(DINAH_NOUL_DESCRIPTIONS.true, null);
  assert.equal(fixture.model, DINAH_DEFAULT_MODEL);
  assert.equal(fixture.revision, DINAH_DEFAULT_REVISION);
  assert.equal(fixture.file, DINAH_DEFAULT_FILE);
});

test("renderDinahContent mirrors the reference render()", () => {
  assert.equal(renderDinahContent(null), "");
  assert.equal(renderDinahContent(undefined), "");
  assert.equal(renderDinahContent("  padded  "), "padded");
  assert.equal(renderDinahContent(3), "3");
  assert.equal(renderDinahContent(true), "true");
  assert.equal(
    renderDinahContent({ b: 1, a: "ünïcode ✓" }),
    '{"a":"ünïcode ✓","b":1}');
  assert.equal(
    renderDinahContent(["x", null, true, { b: 2, a: 1 }]),
    '["x",null,true,{"a":1,"b":2}]');
  assert.equal(
    renderDinahContent({ "😀": 1, "\uE000": 2 }),
    '{"\uE000":2,"😀":1}');
  assert.equal(renderDinahContent({ ab: 1, a: 2 }), '{"a":2,"ab":1}');
  const unicodeCase = fixture.cases.find((c) => c.name === "unicode-object-state");
  assert.equal(renderDinahContent(unicodeCase.state), unicodeCase.stateRendered);
});

test("encodeDinahQuestions reproduces the fixture sequence layout", () => {
  for (const c of fixture.cases) {
    if (!c.questions) continue;
    const record = encodeCase(c);
    assert.equal(record.rows.length, c.questions.length, `${c.name}: row count`);
    assert.equal(record.length, Math.max(...c.questions.map((q) => q.ids.length)),
      `${c.name}: longest real length`);
    assert.equal(record.paddedLength % fixture.config.padMultiple, 0,
      `${c.name}: padded length is a multiple`);
    assert.equal(record.truncated, false, `${c.name}: never truncated`);
    record.rows.forEach((row, i) => {
      const ref = c.questions[i];
      assert.equal(row.type, ref.type, `${c.name}[${i}]: type`);
      assert.equal(row.qtype, ref.qtype, `${c.name}[${i}]: qtype`);
      assert.equal(row.instructions, ref.instructionsRendered,
        `${c.name}[${i}]: instructions`);
      assert.deepEqual(row.options, ref.optionContents, `${c.name}[${i}]: options`);
      assert.deepEqual(row.optionIds, ref.pieces.options, `${c.name}[${i}]: option ids`);
      assert.deepEqual(row.ids, ref.ids, `${c.name}[${i}]: ids`);
      assert.deepEqual(row.optPositions, ref.optPositions,
        `${c.name}[${i}]: opt positions`);
    });
  }
});

test("encodeDinahQuestions renders an empty state without calling encode", () => {
  const record = encodeDinahQuestions({
    encode: (text) => (text === "" ? [9] : [7, 8]),
    stateText: "",
    questions: normalizeQuestions([
      { type: "choice", instructions: "Pick one", options: ["a", "b"] },
    ]),
    maxLength: 100,
    padMultiple: 8,
    clsId: 1,
    sepId: 2,
    optId: 3,
  });
  assert.deepEqual(record.rows[0].ids, [1, 7, 8, 2, 2, 3, 7, 8, 3, 7, 8]);
  assert.equal(record.paddedLength, 16);
});

test("encodeDinahQuestions renders an empty option with no tokens", () => {
  const record = encodeDinahQuestions({
    encode: (text) => [text.length],
    stateText: "",
    questions: normalizeQuestions([
      { type: "choice", instructions: "Pick one", options: ["a", "", "b"] },
    ]),
    maxLength: 100,
    padMultiple: 8,
    clsId: 1,
    sepId: 2,
    optId: 3,
  });
  assert.deepEqual(record.rows[0].optionIds, [[1], [], [1]]);
});

test("encodeDinahQuestions refuses an over-long request", () => {
  const c = fixture.cases.find((caseFixture) => caseFixture.expectedError === "RangeError");
  assert.ok(c.requiredLength > fixture.config.maxLength);
  assert.throws(
    () => encodeDinahQuestions({
      encode: (text) => new Array(Math.max(1, text.length)).fill(5),
      stateText: c.stateRendered,
      questions: normalizeQuestions(c.questionDefs),
      maxLength: fixture.config.maxLength,
      padMultiple: fixture.config.padMultiple,
      clsId: fixture.specialTokens.cls,
      sepId: fixture.specialTokens.sep,
      optId: fixture.specialTokens.opt,
    }),
    RangeError);
});

test("encodeDinahQuestions validates its inputs", () => {
  const question = normalizeQuestions([
    { type: "choice", instructions: "Pick one", options: ["a", "b"] },
  ]);
  assert.throws(
    () => encodeDinahQuestions({ encode: null, stateText: "", questions: question }),
    /encode must be a function/);
  assert.throws(
    () => encodeDinahQuestions({ encode: () => [1], stateText: "", questions: [] }),
    /has no questions/);
  assert.throws(
    () => encodeDinahQuestions({
      encode: () => [1], stateText: "", questions: question, padMultiple: 0,
    }),
    /padMultiple must be a positive integer/);
  assert.throws(
    () => encodeDinahQuestions({
      encode: () => [1], stateText: "", questions: question, maxLength: 0,
    }),
    /maxLength must be a positive integer/);
  assert.throws(
    () => encodeDinahQuestions({
      encode: () => [1],
      stateText: "",
      questions: [{ type: "bogus", instructions: "x", options: ["a", "b"] }],
    }),
    /unsupported question type bogus/);
  assert.throws(
    () => encodeDinahQuestions({
      encode: () => [1],
      stateText: "",
      questions: [{ type: "choice", instructions: "x", options: ["a"] }],
    }),
    /at least two options/);
});

test("packDinahBatch matches the fixture batch and masks padding", () => {
  for (const c of fixture.cases) {
    if (!c.questions) continue;
    const record = encodeCase(c);
    const batch = packDinahBatch(record.rows, {
      padId: fixture.specialTokens.pad,
      padMultiple: fixture.config.padMultiple,
    });
    assert.equal(batch.B, c.batch.ids.length, `${c.name}: B`);
    assert.equal(batch.L, c.batch.L, `${c.name}: L`);
    assert.equal(batch.n, c.batch.n, `${c.name}: n`);
    assert.equal(batch.length, record.length, `${c.name}: real length`);
    assert.deepEqual(Array.from(batch.ids, Number), c.batch.ids.flat(), `${c.name}: ids`);
    assert.deepEqual(Array.from(batch.padMask), c.batch.padMask.flat(), `${c.name}: pad mask`);
    assert.deepEqual(Array.from(batch.optPositions, Number), c.batch.optPositions.flat(),
      `${c.name}: opt positions`);
    assert.deepEqual(Array.from(batch.optMask), c.batch.optMask.flat(), `${c.name}: opt mask`);
    assert.deepEqual(Array.from(batch.qtype, Number), c.batch.qtype, `${c.name}: qtype`);
  }
});

test("packDinahBatch uses pinned defaults and validates arguments", () => {
  const c = fixture.cases[0];
  const record = encodeCase(c);
  const batch = packDinahBatch(record.rows);
  assert.equal(batch.L, 64);
  assert.equal(Number(batch.ids[record.length]), DINAH_DEFAULTS.padTokenId);
  assert.equal(batch.padMask[record.length], 0);
  const narrow = packDinahBatch(record.rows, { padMultiple: 8 });
  assert.equal(narrow.L, Math.ceil(record.length / 8) * 8);
  assert.throws(() => packDinahBatch([]), /empty batch/);
  assert.throws(
    () => packDinahBatch([{ ids: [1], optPositions: [] }]),
    /at least one option/);
  assert.throws(
    () => packDinahBatch(record.rows, { padMultiple: 0 }),
    /padMultiple must be a positive integer/);
});

test("dinahTemperature indexes the reference calibration table", () => {
  assert.equal(dinahTemperature(DINAH_QTYPE.noul, 2), 1.3);
  assert.equal(dinahTemperature(DINAH_QTYPE.noul, 1), 1.3);
  assert.equal(dinahTemperature(DINAH_QTYPE.choice, 3), 1);
  assert.equal(dinahTemperature(DINAH_QTYPE.choice, 4), 1.4);
  assert.equal(dinahTemperature(DINAH_QTYPE.choice, 5), 1.35);
  assert.equal(dinahTemperature(DINAH_QTYPE.choice, 99), 1);
  assert.equal(dinahTemperature(DINAH_QTYPE.score, 5), 1.3);
  assert.throws(() => dinahTemperature(9, 2), /no temperature row/);
  assert.throws(() => dinahTemperature(0, 2, "bad"), /no temperature row/);
  assert.throws(() => dinahTemperature(0, 2, [[]]), /no temperature row/);
  assert.throws(() => dinahTemperature(0, 2, [[0]]), /invalid temperature/);
  assert.throws(() => dinahTemperature(0, 2, [[Number.NaN]]), /invalid temperature/);
});

test("dinahConfidence applies the Platt map and clamps", () => {
  const expected = 1 / (1 + Math.exp(-(0.7 * 5.247064 - 0.1)));
  assert.ok(Math.abs(dinahConfidence(5.247064) - expected) <= 1e-12);
  assert.ok(dinahConfidence(1000) > 0.9999);
  assert.ok(dinahConfidence(-1000) < 1e-9);
  assert.ok(Math.abs(dinahConfidence(10, [1, 0]) - 1 / (1 + Math.exp(-10))) <= 1e-12);
  assert.ok(Math.abs(dinahConfidence(10, ["bad", "bad"]) - 1 / (1 + Math.exp(-10))) <= 1e-12);
  assert.equal(dinahConfidence(0, []), 0.5);
  assert.throws(() => dinahConfidence(Number.NaN), /confidence logit must be finite/);
});

test("dinahAnswersFromLogits decodes the fixture answers", () => {
  for (const c of fixture.cases) {
    if (!c.questions) continue;
    const questions = normalized(c);
    const single = dinahAnswersFromLogits({
      logits: c.questions.map((q) => q.logits),
      confLogits: c.questions.map((q) => q.confLogit),
      questions,
      temperature: fixture.config.temperature,
      platt: fixture.config.platt,
    });
    single.forEach((answer, i) => assertAnswer(answer, c.questions[i].answer,
      `${c.name}[${i}] single`));
    const batched = dinahAnswersFromLogits({
      logits: c.batch.logits,
      confLogits: c.batch.confLogit,
      questions,
      temperature: fixture.config.temperature,
      platt: fixture.config.platt,
    });
    batched.forEach((answer, i) => assertAnswer(answer, c.batch.answers[i],
      `${c.name}[${i}] batch`));
  }
});

test("dinahAnswersFromLogits validates shapes and question types", () => {
  const question = normalizeQuestions([
    { type: "choice", instructions: "Pick one", options: ["a", "b"] },
  ]);
  assert.throws(
    () => dinahAnswersFromLogits({ logits: null, confLogits: [0], questions: question }),
    /logits must be an array/);
  assert.throws(
    () => dinahAnswersFromLogits({ logits: [[0, 0]], confLogits: null, questions: question }),
    /confLogits must be an array/);
  assert.throws(
    () => dinahAnswersFromLogits({ logits: [[0, 0]], confLogits: [0], questions: null }),
    /questions must be an array/);
  assert.throws(
    () => dinahAnswersFromLogits({ logits: [], confLogits: [0], questions: question }),
    /got 0 logit rows and 1 confidences for 1 questions/);
  assert.throws(
    () => dinahAnswersFromLogits({ logits: [[0, 0]], confLogits: [], questions: question }),
    /got 1 logit rows and 0 confidences for 1 questions/);
  assert.throws(
    () => dinahAnswersFromLogits({ logits: [null], confLogits: [0], questions: question }),
    /has no logit row/);
  assert.throws(
    () => dinahAnswersFromLogits({ logits: [undefined], confLogits: [0], questions: question }),
    /has no logit row/);
  assert.throws(
    () => dinahAnswersFromLogits({ logits: [5], confLogits: [0], questions: question }),
    /has no logit row/);
  assert.throws(
    () => dinahAnswersFromLogits({ logits: [[0]], confLogits: [0], questions: question }),
    /has 1 logits for 2 options/);
  assert.throws(
    () => dinahAnswersFromLogits({
      logits: [[0, 0]],
      confLogits: [0],
      questions: [{ type: "bogus", options: ["a", "b"] }],
    }),
    /unsupported question type bogus/);
});

test("createDinahDecider replays the fixture batch through one graph call", async () => {
  const c = fixture.cases[0];
  const calls = [];
  const opens = [];
  const session = fixtureBatchSession(c, calls);
  const decider = await createDinahDecider(baseOptions({
    sessionFactory: async (url, options) => {
      opens.push({ url, options });
      return session;
    },
  }));
  assert.equal(decider.info.family, "dinah");
  assert.equal(decider.info.model, DINAH_DEFAULT_MODEL);
  assert.equal(decider.info.revision, DINAH_DEFAULT_REVISION);
  assert.equal(decider.info.file, DINAH_DEFAULT_FILE);
  assert.equal(decider.info.device, "wasm");
  assert.equal(decider.info.maxLen, fixture.config.maxLength);
  assert.match(decider.info.calibrationSource, /config\.json$/);
  assert.equal(opens.length, 1);
  assert.deepEqual(opens[0].options.executionProviders, ["wasm"]);
  assert.match(opens[0].url, /onnx\/model_int8\.onnx$/);

  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(calls.length, 1);
  assert.deepEqual(calls[0].ids.dims, [c.batch.ids.length, c.batch.L]);
  assert.deepEqual(Array.from(calls[0].ids.data, Number), c.batch.ids.flat());
  assert.deepEqual(Array.from(calls[0].pad_mask.data), c.batch.padMask.flat());
  assert.deepEqual(calls[0].opt_positions.dims, [c.batch.ids.length, c.batch.n]);
  assert.deepEqual(Array.from(calls[0].opt_positions.data, Number), c.batch.optPositions.flat());
  assert.deepEqual(Array.from(calls[0].opt_mask.data), c.batch.optMask.flat());
  assert.deepEqual(Array.from(calls[0].qtype.data, Number), c.batch.qtype);
  assert.equal(result.truncated, false);
  assert.equal(result.length, Math.max(...c.questions.map((q) => q.ids.length)));
  assert.equal(result.prompts.length, 1);
  assert.equal(result.prompts[0], `decoded:${c.questions[0].ids.join(" ")}`);
  assert.ok(result.timings.totalMs >= 0 && result.timings.runMs >= 0);
  result.answers.forEach((answer, i) =>
    assertAnswer(answer, c.batch.answers[i], `replay[${i}]`));
  await decider.dispose();
});

test("createDinahDecider chunks by batchSize", async () => {
  const c = fixture.cases[0];
  const calls = [];
  const decider = await createDinahDecider(baseOptions({
    sessionFactory: async () => perQuestionSession(c, calls),
    batchSize: 2,
  }));
  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(calls.length, 2);
  assert.deepEqual(calls.map((call) => call.qtype.dims[0]), [2, 1]);
  assert.deepEqual(Array.from(calls[0].qtype.data, Number), [DINAH_QTYPE.choice, DINAH_QTYPE.noul]);
  assert.deepEqual(Array.from(calls[1].qtype.data, Number), [DINAH_QTYPE.score]);
  assert.deepEqual(calls[0].opt_mask.dims, [2, 3]);
  assert.deepEqual(calls[1].opt_mask.dims, [1, 5]);
  result.answers.forEach((answer, i) =>
    assertAnswer(answer, c.questions[i].answer, `chunk[${i}]`));
  await decider.dispose();
});

test("createDinahDecider falls back to pinned defaults when config is absent", async () => {
  const c = fixture.cases[1];
  const calls = [];
  const decider = await createDinahDecider(baseOptions({
    fetchImpl: async () => ({ ok: false, status: 404 }),
    sessionFactory: async () => fixtureBatchSession(c, calls),
  }));
  assert.equal(decider.info.calibrationSource, null);
  assert.equal(decider.info.maxLen, 8192);
  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(calls.length, 1);
  assertAnswer(result.answers[0], c.batch.answers[0], "defaults");
  await decider.dispose();

  const thrownCalls = [];
  const thrown = await createDinahDecider(baseOptions({
    fetchImpl: async () => {
      throw new Error("offline");
    },
    sessionFactory: async () => fixtureBatchSession(c, thrownCalls),
    maxLen: 128,
    batchSize: 0,
  }));
  assert.equal(thrown.info.calibrationSource, null);
  assert.equal(thrown.info.maxLen, 128);
  const second = await thrown.decide(c.state, c.questionDefs);
  assert.equal(thrownCalls.length, 1);
  assertAnswer(second.answers[0], c.questions[0].answer, "overridden maxLen");
  await thrown.dispose();

  const zeroCalls = [];
  const zero = await createDinahDecider(baseOptions({
    fetchImpl: async () => ({ ok: false, status: 404 }),
    sessionFactory: async () => fixtureBatchSession(c, zeroCalls),
    maxLen: 0,
  }));
  assert.equal(zero.info.maxLen, 8192);
  await zero.decide(c.state, c.questionDefs);
  assert.equal(zeroCalls.length, 1);
  await zero.dispose();
});

test("createDinahDecider tolerates a config without the dinah block", async () => {
  const c = fixture.cases[1];
  const calls = [];
  const decider = await createDinahDecider(baseOptions({
    fetchImpl: configFetch({}),
    sessionFactory: async () => fixtureBatchSession(c, calls),
  }));
  assert.match(decider.info.calibrationSource, /config\.json$/);
  assert.equal(decider.info.maxLen, 8192);
  const result = await decider.decide(c.state, c.questionDefs);
  assertAnswer(result.answers[0], c.questions[0].answer, "empty config");
  await decider.dispose();

  const partialCalls = [];
  const partial = await createDinahDecider(baseOptions({
    fetchImpl: configFetch({
      dinah: {
        max_length: 128,
        pad_multiple: 0,
        opt_token: 7,
        opt_token_id: "nope",
        calibration: { temperature: "bad" },
      },
    }),
    sessionFactory: async () => fixtureBatchSession(c, partialCalls),
  }));
  assert.equal(partial.info.maxLen, 128);
  assert.equal(partial.info.calibrationSource === null, false);
  const second = await partial.decide(c.state, c.questionDefs);
  assertAnswer(second.answers[0], c.questions[0].answer, "partial config");
  await partial.dispose();
});

test("createDinahDecider reports webgpu session-open fallback", async () => {
  const c = fixture.cases[1];
  const c2 = fixture.cases[1];
  const c3 = fixture.cases[1];
  const calls = [];
  const providers = [];
  const progress = [];
  const session = fixtureBatchSession(c, calls);
  const decider = await createDinahDecider(baseOptions({
    device: "webgpu",
    onProgress: (event) => progress.push(event),
    sessionFactory: async (url, options) => {
      providers.push(options.executionProviders);
      if (providers.length === 1) throw new Error("no gpu adapter");
      return session;
    },
  }));
  assert.deepEqual(providers, [["webgpu", "wasm"], ["wasm"]]);
  assert.equal(decider.info.device, "wasm");
  assert.match(progress[0].phase, /retrying on wasm/);
  await decider.decide(c2.state, c2.questionDefs);
  await decider.dispose();

  const autoProviders = [];
  const auto = await createDinahDecider(baseOptions({
    device: "auto",
    scope: { navigator: { gpu: {} } },
    sessionFactory: async (url, options) => {
      autoProviders.push(options.executionProviders);
      return fixtureBatchSession(c3, []);
    },
  }));
  assert.deepEqual(autoProviders, [["webgpu", "wasm"]]);
  assert.equal(auto.info.device, "webgpu");
  await auto.dispose();

  const nullScope = await createDinahDecider(baseOptions({
    device: "auto",
    scope: null,
    sessionFactory: async () => fixtureBatchSession(fixture.cases[1], []),
  }));
  assert.equal(nullScope.info.device, "wasm");
  await nullScope.dispose();

  const silent = await createDinahDecider(baseOptions({
    device: "webgpu",
    sessionFactory: async (url, options) => {
      if (options.executionProviders[0] === "webgpu") throw { code: 1 };
      return fixtureBatchSession(fixture.cases[1], []);
    },
  }));
  assert.equal(silent.info.device, "wasm");
  await silent.dispose();

  const bare = await createDinahDecider(baseOptions({
    device: "webgpu",
    onProgress: () => {},
    sessionFactory: async (url, options) => {
      if (options.executionProviders[0] === "webgpu") throw undefined;
      return fixtureBatchSession(fixture.cases[1], []);
    },
  }));
  assert.equal(bare.info.device, "wasm");
  await bare.dispose();

  await assert.rejects(
    createDinahDecider(baseOptions({
      device: "wasm",
      sessionFactory: async () => {
        throw new Error("no wasm");
      },
    })),
    /no wasm/);
});

test("createDinahDecider rejects invalid graph output shapes", async () => {
  const c = fixture.cases[1];
  const runWith = (outputs) => createDinahDecider(baseOptions({
    sessionFactory: async () => ({ run: async () => outputs, release: async () => {} }),
  }));
  const logits = fixtureTensor([0, 0, 0], [1, 3]);
  const conf = fixtureTensor([0], [1]);

  const badLogits = await runWith({
    logits: fixtureTensor([0, 0, 0], [2, 3]),
    conf_logit: conf,
  });
  await assert.rejects(
    badLogits.decide(c.state, c.questionDefs), /invalid logits shape \[2,3\]/);

  const badConf = await runWith({ logits, conf_logit: fixtureTensor([0, 0], [2]) });
  await assert.rejects(
    badConf.decide(c.state, c.questionDefs), /invalid conf_logit shape \[2\]/);

  const noDims = await runWith({
    logits: { data: [], dims: undefined },
    conf_logit: conf,
  });
  await assert.rejects(
    noDims.decide(c.state, c.questionDefs), /invalid logits shape \[undefined\]/);

  const missing = await runWith({});
  await assert.rejects(
    missing.decide(c.state, c.questionDefs), /did not return logits and conf_logit/);

  const fallbackLogits = await runWith({ scores: logits, conf_logit: conf });
  assert.equal((await fallbackLogits.decide(c.state, c.questionDefs)).answers.length, 1);

  const fallbackConf = await runWith({ logits, confidence: conf });
  assert.equal((await fallbackConf.decide(c.state, c.questionDefs)).answers.length, 1);

  const aliasConf = await runWith({ logits, confLogit: conf });
  assert.equal((await aliasConf.decide(c.state, c.questionDefs)).answers.length, 1);
});

test("createDinahDecider validates tokenizer special tokens", async () => {
  const tokenizerFor = (overrides) => ({
    AutoTokenizer: {
      from_pretrained: async () => fakeTokenizer(fixtureEncoder(), { overrides }),
    },
  });
  await assert.rejects(
    createDinahDecider(baseOptions({
      transformers: tokenizerFor({ "[CLS]": undefined }),
    })),
    /tokenizer has no \[CLS\] token/);
  await assert.rejects(
    createDinahDecider(baseOptions({
      transformers: tokenizerFor({ "[OPT]": undefined }),
    })),
    /tokenizer has no \[OPT\] token/);
  await assert.rejects(
    createDinahDecider(baseOptions({
      transformers: tokenizerFor({ "[OPT]": 999 }),
    })),
    /tokenizer \[OPT\] id 999 disagrees with config 50368/);
});

test("createDinahDecider sets wasmPaths and reports a broken env", async () => {
  const c = fixture.cases[1];
  const ort = { Tensor, env: { wasm: {} } };
  const decider = await createDinahDecider(baseOptions({
    ort,
    wasmPaths: "custom/",
    sessionFactory: async () => fixtureBatchSession(c, []),
  }));
  assert.equal(ort.env.wasm.wasmPaths, "custom/");
  await decider.dispose();

  const seen = [];
  const restore = setOptionalFailureHook({ listener: (error) => seen.push(error) });
  try {
    const broken = await createDinahDecider(baseOptions({
      ort: { Tensor, env: {} },
      wasmPaths: "custom/",
      sessionFactory: async () => fixtureBatchSession(c, []),
    }));
    assert.equal(broken.info.family, "dinah");
    assert.equal(seen.length, 1);
    await broken.dispose();
  } finally {
    restore();
  }
});

test("createDinahDecider dispose swallows release errors", async () => {
  const c = fixture.cases[1];
  const session = fixtureBatchSession(c, []);
  session.release = async () => {
    throw new Error("release failed");
  };
  const decider = await createDinahDecider(baseOptions({
    sessionFactory: async () => session,
  }));
  const seen = [];
  const restore = setOptionalFailureHook({ listener: (error) => seen.push(error) });
  try {
    await decider.dispose();
  } finally {
    restore();
  }
  assert.equal(seen.length, 1);
  assert.match(seen[0].message, /release failed/);

  const noRelease = await createDinahDecider(baseOptions({
    sessionFactory: async () => ({ run: async () => ({}) }),
  }));
  await noRelease.dispose();
});

test("createDinahDecider serializes concurrent decide calls", async () => {
  const c = fixture.cases[0];
  let active = 0;
  let maxActive = 0;
  const session = {
    run: async (inputs) => {
      active++;
      maxActive = Math.max(maxActive, active);
      await new Promise((resolve) => setTimeout(resolve, 5));
      active--;
      const B = inputs.qtype.dims[0];
      const n = inputs.opt_mask.dims[1];
      return {
        logits: fixtureTensor(new Array(B * n).fill(0), [B, n]),
        conf_logit: fixtureTensor(new Array(B).fill(0), [B]),
      };
    },
    release: async () => {},
  };
  const decider = await createDinahDecider(baseOptions({
    sessionFactory: async () => session,
  }));
  const [first, second] = await Promise.all([
    decider.decide(c.state, c.questionDefs),
    decider.decide(c.state, c.questionDefs),
  ]);
  assert.equal(maxActive, 1);
  assert.equal(first.answers.length, c.questionDefs.length);
  assert.equal(second.answers.length, c.questionDefs.length);
  await decider.dispose();
});

test("createDinahDecider uses the default session factory and external data", async () => {
  const c = fixture.cases[1];
  const opens = [];
  const external = new Uint8Array([5, 6]);
  const model = new Uint8Array([1, 2, 3, 4]);
  const ort = {
    Tensor,
    env: { wasm: {} },
    InferenceSession: {
      create: async (bytes, options) => {
        opens.push({ bytes, options });
        return fixtureBatchSession(c, []);
      },
    },
  };
  const fetchImpl = async (url, init = {}) => {
    const target = String(url);
    if (target.endsWith("config.json")) {
      return { ok: true, json: async () => dinahConfigJson() };
    }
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
  const decider = await createDinahDecider(baseOptions({ ort, fetchImpl, onProgress: () => {} }));
  assert.equal(opens.length, 1);
  assert.deepEqual(Array.from(opens[0].bytes), [1, 2, 3, 4]);
  assert.deepEqual(opens[0].options.executionProviders, ["wasm"]);
  assert.equal(opens[0].options.externalData.length, 1);
  assert.match(opens[0].options.externalData[0].path, /\.onnx\.data$/);
  assert.deepEqual(Array.from(opens[0].options.externalData[0].data), [5, 6]);
  const result = await decider.decide(c.state, c.questionDefs);
  assertAnswer(result.answers[0], c.questions[0].answer, "default factory");
  await decider.dispose();

  const noExternalOpens = [];
  const noExternalOrt = {
    ...ort,
    InferenceSession: {
      create: async (bytes, options) => {
        noExternalOpens.push({ bytes, options });
        return fixtureBatchSession(c, []);
      },
    },
  };
  const noExternal = await createDinahDecider(baseOptions({
    ort: noExternalOrt,
    fetchImpl: async (url, init = {}) => {
      const target = String(url);
      if (target.endsWith("config.json")) {
        return { ok: true, json: async () => dinahConfigJson() };
      }
      if (init.method === "HEAD") return { ok: false, status: 404 };
      if (target.endsWith(".onnx")) {
        return { ok: true, arrayBuffer: async () => model.buffer };
      }
      return { ok: false, status: 404 };
    },
  }));
  assert.equal(noExternalOpens[0].options.externalData, undefined);
  await noExternal.dispose();
});

test("createDinahDecider joins ids when decode throws", async () => {
  const c = fixture.cases[1];
  const decider = await createDinahDecider(baseOptions({
    transformers: {
      AutoTokenizer: {
        from_pretrained: async () =>
          fakeTokenizer(fixtureEncoder(), { decode: () => { throw new Error("no decode"); } }),
      },
    },
    sessionFactory: async () => fixtureBatchSession(c, []),
  }));
  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(result.prompts[0], c.questions[0].ids.join(" "));
  await decider.dispose();
});

test("createDinahDecider renders a null state as empty", async () => {
  const c = fixture.cases[1];
  const decider = await createDinahDecider(baseOptions({
    sessionFactory: async () => fixtureBatchSession(c, []),
  }));
  const result = await decider.decide(null, c.questionDefs);
  assert.equal(result.answers.length, 1);
  await decider.dispose();
});

test("createDinahDecider lazily imports the optional runtimes", async () => {
  const c = fixture.cases[1];
  const ortDecider = await createDinahDecider({
    transformers: {
      AutoTokenizer: { from_pretrained: async () => fakeTokenizer(fixtureEncoder()) },
    },
    device: "wasm",
    sessionFactory: async () => fixtureBatchSession(c, []),
    fetchImpl: configFetch(dinahConfigJson()),
  });
  const ortResult = await ortDecider.decide(c.state, c.questionDefs);
  assert.equal(ortResult.answers.length, 1);
  await ortDecider.dispose();

  const original = transformersModule.AutoTokenizer.from_pretrained;
  transformersModule.AutoTokenizer.from_pretrained = async () => fakeTokenizer(fixtureEncoder());
  try {
    const tfDecider = await createDinahDecider({
      ort: { Tensor },
      device: "wasm",
      sessionFactory: async () => fixtureBatchSession(c, []),
      fetchImpl: configFetch(dinahConfigJson()),
    });
    const tfResult = await tfDecider.decide(c.state, c.questionDefs);
    assert.equal(tfResult.answers.length, 1);
    await tfDecider.dispose();
  } finally {
    transformersModule.AutoTokenizer.from_pretrained = original;
  }
});
