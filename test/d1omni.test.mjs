import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import {
  D1OMNI_DEFAULT_FILE,
  D1OMNI_DEFAULT_MODEL,
  D1OMNI_DEFAULT_REVISION,
  D1OMNI_DEFAULTS,
  D1OMNI_MAX_POSITIONS,
  D1OMNI_NOUL_LABELS,
  D1OMNI_OPTION_PREFIX,
  D1OMNI_Q8_FILE,
  D1OMNI_QTYPE,
  D1OMNI_QTYPE_NAMES,
  buildD1OmniPrompt,
  createD1OmniDecider,
  d1OmniAnswersFromLogits,
  d1OmniMarkers,
  d1OmniQuestionType,
  renderD1OmniContent,
} from "../src/d1omni.mjs";
import {
  d1OmniEscape,
  d1OmniOptionTexts,
} from "../src/d1omni/protocol.mjs";
import { normalizeQuestions } from "../src/questions.mjs";
import { setOptionalFailureHook } from "../src/util.mjs";
import * as transformersModule from "@huggingface/transformers";

const fixture = JSON.parse(readFileSync(
  fileURLToPath(new URL("./fixtures/d1omni-protocol.json", import.meta.url)), "utf8"));

const TOKEN_IDS = {
  "<|startoftext|>": fixture.specialTokens.bos,
  "<|pad|>": fixture.specialTokens.pad,
  "<|reserved_7|>": fixture.specialTokens.state,
  "<|reserved_8|>": fixture.specialTokens.q,
  "<|reserved_9|>": fixture.specialTokens.opt,
  "<|reserved_10|>": fixture.specialTokens.optEnd,
  "<|reserved_11|>": fixture.specialTokens.decide,
  "<|mask|>": fixture.specialTokens.marker,
};

function fixtureTokenId(token) {
  return TOKEN_IDS[token];
}

function fixtureEncoder() {
  const map = new Map();
  for (const c of fixture.cases) {
    if (!c.questions) continue;
    map.set(c.stateEncoded, c.questions[0].pieces.state);
    for (const q of c.questions) {
      map.set(d1OmniEscape(q.instructions), q.pieces.instructions);
      q.optionEncoded.forEach((text, i) => map.set(text, q.pieces.options[i]));
    }
  }
  return (text) => {
    if (!map.has(text)) {
      throw new Error(`unexpected encode() input: ${JSON.stringify(String(text).slice(0, 80))}`);
    }
    return map.get(text);
  };
}

function fakeTokenizer(encoder, { decode, overrides, bos, pad } = {}) {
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
  if (bos !== undefined) tok.bos_token_id = bos;
  if (pad !== undefined) tok.pad_token_id = pad;
  return tok;
}

class Tensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

function fixtureTensor(values, dims) {
  return new Tensor("float32", Float32Array.from(values), dims);
}

function configFetch(config = { max_length: 16384 }) {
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
          return fakeTokenizer(fixtureEncoder(), {
            bos: fixture.specialTokens.bos,
            pad: fixture.specialTokens.pad,
          });
        },
      },
    },
    device: "wasm",
    fetchImpl: configFetch(),
    ...overrides,
  };
}

function normalized(caseFixture) {
  return normalizeQuestions(caseFixture.questionDefs);
}

function buildPrompts(caseFixture, overrides = {}) {
  return normalized(caseFixture).map((question) => buildD1OmniPrompt({
    encode: fixtureEncoder(),
    tokenId: fixtureTokenId,
    bosId: fixture.specialTokens.bos,
    state: caseFixture.state,
    question,
    maxLen: fixture.config.maxLen,
    ...overrides,
  }));
}

function batchSession(caseFixture, calls) {
  return {
    run: async (inputs) => {
      calls.push(inputs);
      const rows = caseFixture.batch.logits;
      return {
        logits: fixtureTensor(rows.flat(), [rows.length, caseFixture.batch.K]),
      };
    },
    release: async () => {},
  };
}

function singleSession(caseFixture, calls) {
  let offset = 0;
  return {
    run: async (inputs) => {
      calls.push(inputs);
      const B = inputs.qtype.dims[0];
      const K = inputs.marker_pos.dims[1];
      const rows = [];
      for (let i = 0; i < B; i++) {
        const q = caseFixture.questions[offset + i];
        rows.push(Array.from({ length: K }, (_, j) => q.logits[j] ?? -10000));
      }
      offset += B;
      return { logits: fixtureTensor(rows.flat(), [B, K]) };
    },
    release: async () => {},
  };
}

function zeroSession(calls) {
  return {
    run: async (inputs) => {
      calls.push(inputs);
      const B = inputs.qtype.dims[0];
      const K = inputs.marker_pos.dims[1];
      return { logits: fixtureTensor(new Array(B * K).fill(0), [B, K]) };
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
    assert.deepEqual(actual.legend, expected.legend, `${label}: legend`);
  }
}

test("d1-omni constants match the pinned checkpoint", () => {
  assert.equal(D1OMNI_DEFAULT_MODEL, "onnx-community/d1-omni-600M-ONNX");
  assert.equal(D1OMNI_DEFAULT_REVISION, "4ebc1b97bf1477485371c79d1cf8d5e4e8eebfa0");
  assert.equal(D1OMNI_DEFAULT_FILE, "onnx/model_q4.onnx");
  assert.equal(D1OMNI_Q8_FILE, "onnx/model_quantized.onnx");
  assert.equal(D1OMNI_MAX_POSITIONS, 896);
  assert.equal(D1OMNI_DEFAULTS.maxLen, 896);
  assert.equal(D1OMNI_DEFAULTS.batchSize, 8);
  assert.deepEqual(D1OMNI_QTYPE, { choice: 0, score: 1, noul: 2 });
  assert.deepEqual(D1OMNI_QTYPE_NAMES, ["choice", "score", "noul"]);
  assert.deepEqual(D1OMNI_NOUL_LABELS, ["no", "yes"]);
  assert.equal(D1OMNI_OPTION_PREFIX, " ");
  assert.equal(fixture.model, D1OMNI_DEFAULT_MODEL);
  assert.equal(fixture.revision, D1OMNI_DEFAULT_REVISION);
  assert.equal(fixture.file, D1OMNI_DEFAULT_FILE);
  assert.equal(fixture.license, "LFM Open License v1.0");
  assert.equal(fixture.config.maxLen, D1OMNI_MAX_POSITIONS);
});

test("renderD1OmniContent mirrors prompt.py serialize()", () => {
  assert.equal(renderD1OmniContent("  padded  "), "  padded  ");
  assert.equal(renderD1OmniContent(null), "null");
  assert.equal(renderD1OmniContent(undefined), "null");
  assert.equal(renderD1OmniContent(3), "3");
  assert.equal(renderD1OmniContent(1.5), "1.5");
  assert.equal(renderD1OmniContent(true), "true");
  assert.equal(renderD1OmniContent(["x", null, true]), '["x", null, true]');
  assert.equal(
    renderD1OmniContent({ b: 1, a: "ünïcode ✓" }),
    '{"b": 1, "a": "ünïcode ✓"}');
  assert.equal(renderD1OmniContent({ a: 1, b: undefined }), '{"a": 1}');
  assert.equal(renderD1OmniContent([1, undefined]), "[1, null]");
  assert.equal(renderD1OmniContent(Symbol("x")), "\"Symbol(x)\"");
  const unicodeCase = fixture.cases.find((c) => c.name === "unicode-object-state");
  assert.equal(renderD1OmniContent(unicodeCase.state), unicodeCase.stateRendered);
});

test("d1OmniEscape rewrites reserved-looking text", () => {
  assert.equal(d1OmniEscape("<|reserved_7|>"), "<\u00a6reserved_7\u00a6>");
  assert.equal(d1OmniEscape("<|mask|> and <|x_1|>"), "<\u00a6mask\u00a6> and <\u00a6x_1\u00a6>");
  assert.equal(d1OmniEscape("plain"), "plain");
  assert.equal(d1OmniEscape("a <|not valid|> b"), "a <|not valid|> b");
  assert.equal(d1OmniEscape(7), "7");
});

test("d1OmniQuestionType maps the reference qtype order", () => {
  assert.equal(d1OmniQuestionType("choice"), 0);
  assert.equal(d1OmniQuestionType("score"), 1);
  assert.equal(d1OmniQuestionType("noul"), 2);
  assert.throws(() => d1OmniQuestionType("bogus"), /unsupported question type bogus/);
});

test("d1OmniOptionTexts renders prompt.py option strings", () => {
  const choice = normalizeQuestions([{
    type: "choice",
    instructions: "Pick one",
    options: ["a", "b", "c", "d", "e"],
    criteria: { a: "alpha", b: { x: 1 }, c: null, d: "" },
  }])[0];
  assert.deepEqual(d1OmniOptionTexts(choice), [
    "a: alpha",
    'b: {"x": 1}',
    "c",
    "d",
    "e",
  ]);

  const bareChoice = normalizeQuestions([{
    type: "choice", instructions: "Pick one", options: ["x", "y"],
  }])[0];
  assert.deepEqual(d1OmniOptionTexts(bareChoice), ["x", "y"]);

  const score = normalizeQuestions([{
    type: "score", instructions: "Rate", options: ["low", "high"],
  }])[0];
  assert.deepEqual(d1OmniOptionTexts(score), ["level 0: low", "level 1: high"]);

  const noul = normalizeQuestions([{
    type: "noul",
    instructions: "Is it?",
    criteria: { false: "no way", true: { detail: 2 } },
  }])[0];
  assert.deepEqual(d1OmniOptionTexts(noul), [
    "false: no way",
    'true: {"detail": 2}',
  ]);

  const aliasNoul = normalizeQuestions([{
    type: "noul",
    instructions: "Is it?",
    criteria: { no: "nope", yes: "yep" },
  }])[0];
  assert.deepEqual(d1OmniOptionTexts(aliasNoul), ["false: nope", "true: yep"]);

  const emptyNoul = normalizeQuestions([{
    type: "noul",
    instructions: "Is it?",
    criteria: { false: "", no: null },
  }])[0];
  assert.deepEqual(d1OmniOptionTexts(emptyNoul), [
    "false: no, the statement does not hold",
    "true: yes, the statement holds",
  ]);

  const nullNoul = normalizeQuestions([{
    type: "noul", instructions: "Is it?", criteria: { no: null },
  }])[0];
  assert.deepEqual(d1OmniOptionTexts(nullNoul), [
    "false: no, the statement does not hold",
    "true: yes, the statement holds",
  ]);

  assert.throws(
    () => d1OmniOptionTexts({ type: "bogus", options: ["a", "b"] }),
    /unsupported question type bogus/);
});

test("buildD1OmniPrompt reproduces the fixture layout", () => {
  for (const c of fixture.cases) {
    if (!c.questions) continue;
    const prompts = buildPrompts(c);
    prompts.forEach((prompt, i) => {
      const ref = c.questions[i];
      assert.equal(prompt.type, ref.type, `${c.name}[${i}]: type`);
      assert.equal(prompt.qtype, ref.qtype, `${c.name}[${i}]: qtype`);
      assert.equal(prompt.instructions, ref.instructions, `${c.name}[${i}]: instructions`);
      assert.deepEqual(prompt.options, ref.optionTexts, `${c.name}[${i}]: options`);
      assert.deepEqual(prompt.ids, ref.ids, `${c.name}[${i}]: ids`);
      assert.deepEqual(prompt.markers, ref.markers, `${c.name}[${i}]: markers`);
    });
  }
});

test("d1OmniMarkers builds the question segment and local markers", () => {
  const c = fixture.cases[0];
  const questions = normalized(c);
  const prompt = buildD1OmniPrompt({
    encode: fixtureEncoder(),
    tokenId: fixtureTokenId,
    bosId: fixture.specialTokens.bos,
    state: c.state,
    question: questions[0],
  });
  const segment = d1OmniMarkers({
    encode: fixtureEncoder(),
    tokenId: fixtureTokenId,
    question: questions[0],
  });
  const stateLength = prompt.ids.length - segment.ids.length;
  assert.deepEqual(prompt.ids.slice(stateLength), segment.ids);
  assert.deepEqual(
    segment.markers.map((marker) => marker + stateLength),
    prompt.markers);

  const synthetic = d1OmniMarkers({
    encode: (text) => Array.from({ length: text.length }, () => 5),
    tokenId: fixtureTokenId,
    question: { type: "noul", options: ["no", "yes"] },
  });
  assert.equal(synthetic.markers.length, 2);
  assert.ok(synthetic.ids.length > 2);

  const bare = buildD1OmniPrompt({
    encode: (text) => Array.from({ length: text.length }, () => 5),
    tokenId: fixtureTokenId,
    bosId: fixture.specialTokens.bos,
    state: "",
    question: { type: "noul", options: ["no", "yes"] },
  });
  assert.equal(bare.instructions, "");
  assert.equal(bare.qtype, D1OMNI_QTYPE.noul);
});

test("buildD1OmniPrompt validates its arguments and refuses over-long input", () => {
  const question = normalized(fixture.cases[0])[0];
  const encode = fixtureEncoder();
  assert.throws(
    () => d1OmniMarkers({ encode: null, tokenId: fixtureTokenId, question }),
    /encode must be a function/);
  assert.throws(
    () => d1OmniMarkers({ encode, tokenId: null, question }),
    /tokenId must be a function/);
  assert.throws(
    () => buildD1OmniPrompt({
      encode, tokenId: fixtureTokenId, bosId: 1, state: "", question, maxLen: 0,
    }),
    /maxLen must be a positive integer/);
  assert.throws(
    () => buildD1OmniPrompt({
      encode, tokenId: fixtureTokenId, bosId: 1, state: "", question, maxLen: 1.5,
    }),
    /maxLen must be a positive integer/);

  const overlong = fixture.cases.find((c) => c.expectedError === "RangeError");
  const longEncode = () => new Array(2000).fill(5);
  assert.throws(
    () => buildD1OmniPrompt({
      encode: longEncode,
      tokenId: fixtureTokenId,
      bosId: 1,
      state: overlong.state,
      question: normalized(overlong)[0],
      maxLen: fixture.config.maxLen,
    }),
    (error) => error instanceof RangeError && /no truncation/.test(error.message));
});

test("d1OmniAnswersFromLogits decodes fixture answers without temperature", () => {
  for (const c of fixture.cases) {
    if (!c.questions) continue;
    const questions = normalized(c);
    const single = d1OmniAnswersFromLogits({
      logits: c.questions.map((q) => q.logits),
      questions,
    });
    single.forEach((answer, i) => assertAnswer(answer, c.questions[i].answer,
      `${c.name}[${i}] single`));
    const batched = d1OmniAnswersFromLogits({
      logits: c.batch.logits,
      questions,
    });
    batched.forEach((answer, i) => assertAnswer(answer, c.batch.answers[i],
      `${c.name}[${i}] batch`));
  }
});

test("d1OmniAnswersFromLogits validates shapes and question types", () => {
  const questions = normalized(fixture.cases[0]);
  assert.throws(
    () => d1OmniAnswersFromLogits({ logits: null, questions }),
    /logits must be an array/);
  assert.throws(
    () => d1OmniAnswersFromLogits({ logits: [[0, 0]], questions: null }),
    /questions must be an array/);
  assert.throws(
    () => d1OmniAnswersFromLogits({ logits: [], questions }),
    /got 0 logit rows for 3 questions/);
  assert.throws(
    () => d1OmniAnswersFromLogits({ logits: [null, [0], [0]], questions }),
    /question 0 has no logit row/);
  assert.throws(
    () => d1OmniAnswersFromLogits({ logits: [undefined, [0], [0]], questions }),
    /question 0 has no logit row/);
  assert.throws(
    () => d1OmniAnswersFromLogits({ logits: [5, [0], [0]], questions }),
    /question 0 has no logit row/);
  assert.throws(
    () => d1OmniAnswersFromLogits({ logits: [[0], [0, 0], [0, 0, 0, 0]], questions }),
    /question 0 has 1 logits for 3 options/);
  assert.throws(
    () => d1OmniAnswersFromLogits({
      logits: [[0, 0]],
      questions: [{ type: "bogus", options: ["a", "b"] }],
    }),
    /unsupported question type bogus/);
});

test("createD1OmniDecider replays one fixture batch through one graph call", async () => {
  const c = fixture.cases[0];
  const calls = [];
  const opens = [];
  const decider = await createD1OmniDecider(baseOptions({
    sessionFactory: async (url, options) => {
      opens.push({ url, options });
      return batchSession(c, calls);
    },
  }));
  assert.equal(decider.info.family, "d1-omni");
  assert.equal(decider.info.model, D1OMNI_DEFAULT_MODEL);
  assert.equal(decider.info.revision, D1OMNI_DEFAULT_REVISION);
  assert.equal(decider.info.file, D1OMNI_DEFAULT_FILE);
  assert.equal(decider.info.device, "wasm");
  assert.equal(decider.info.maxLen, fixture.config.maxLen);
  assert.match(decider.info.configSource, /config\.json$/);
  assert.equal(opens.length, 1);
  assert.deepEqual(opens[0].options.executionProviders, ["wasm"]);
  assert.match(opens[0].url, /onnx\/model_q4\.onnx$/);

  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(calls.length, 1);
  const call = calls[0];
  assert.deepEqual(call.input_ids.dims, [c.batch.B, c.batch.L]);
  assert.deepEqual(Array.from(call.input_ids.data, Number), c.batch.inputIds.flat());
  assert.deepEqual(Array.from(call.attention_mask.data, Number), c.batch.attentionMask.flat());
  assert.deepEqual(call.prefix_len.dims, [c.batch.B]);
  assert.deepEqual(Array.from(call.prefix_len.data, Number), new Array(c.batch.B).fill(0));
  assert.deepEqual(call.marker_pos.dims, [c.batch.B, c.batch.K]);
  assert.deepEqual(Array.from(call.marker_pos.data, Number), c.batch.markerPos.flat());
  assert.deepEqual(Array.from(call.marker_mask.data, Number), c.batch.markerMask.flat());
  assert.deepEqual(Array.from(call.qtype.data, Number), c.batch.qtype);
  assert.equal(result.truncated, false);
  assert.equal(result.length, Math.max(...c.questions.map((q) => q.ids.length)));
  assert.equal(result.prompts.length, c.questions.length);
  assert.equal(result.prompts[0], `decoded:${c.questions[0].ids.join(" ")}`);
  assert.ok(result.timings.totalMs >= 0 && result.timings.runMs >= 0);
  result.answers.forEach((answer, i) =>
    assertAnswer(answer, c.batch.answers[i], `replay[${i}]`));
  await decider.dispose();
});

test("createD1OmniDecider replays per-row outputs with batchSize 1", async () => {
  for (const c of fixture.cases) {
    if (!c.questions) continue;
    const calls = [];
    const decider = await createD1OmniDecider(baseOptions({
      sessionFactory: async () => singleSession(c, calls),
      batchSize: 1,
    }));
    const result = await decider.decide(c.state, c.questionDefs);
    assert.equal(calls.length, c.questions.length, `${c.name}: one forward per row`);
    calls.forEach((call, i) => {
      const ref = c.questions[i];
      assert.deepEqual(call.input_ids.dims, [1, ref.ids.length]);
      assert.deepEqual(Array.from(call.input_ids.data, Number), ref.ids);
      assert.deepEqual(Array.from(call.attention_mask.data, Number), new Array(ref.ids.length).fill(1));
      assert.deepEqual(call.marker_pos.dims, [1, ref.markers.length]);
      assert.deepEqual(Array.from(call.marker_pos.data, Number), ref.markers);
      assert.deepEqual(Array.from(call.marker_mask.data, Number), new Array(ref.markers.length).fill(1));
      assert.deepEqual(Array.from(call.qtype.data, Number), [ref.qtype]);
      assert.equal(result.prompts[i], `decoded:${ref.ids.join(" ")}`);
    });
    result.answers.forEach((answer, i) =>
      assertAnswer(answer, c.questions[i].answer, `${c.name}[${i}]`));
    await decider.dispose();
  }
});

test("createD1OmniDecider chunks rows by batchSize", async () => {
  const c = fixture.cases[0];
  const calls = [];
  const decider = await createD1OmniDecider(baseOptions({
    sessionFactory: async () => zeroSession(calls),
    batchSize: 2,
  }));
  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(calls.length, 2);
  assert.deepEqual(calls[0].qtype.dims, [2]);
  assert.deepEqual(Array.from(calls[0].qtype.data, Number), [D1OMNI_QTYPE.choice, D1OMNI_QTYPE.noul]);
  assert.deepEqual(calls[0].marker_pos.dims, [2, 3]);
  assert.deepEqual(calls[0].input_ids.dims, [2, 65]);
  assert.deepEqual(Array.from(calls[0].marker_pos.data, Number), [
    ...c.questions[0].markers,
    ...c.questions[1].markers,
    0,
  ]);
  assert.deepEqual(calls[1].qtype.dims, [1]);
  assert.deepEqual(Array.from(calls[1].qtype.data, Number), [D1OMNI_QTYPE.score]);
  assert.deepEqual(calls[1].marker_pos.dims, [1, 4]);
  assert.deepEqual(calls[1].input_ids.dims, [1, 69]);
  assert.equal(result.answers.length, 3);
  assert.equal(result.answers[1].noul, 0.5);
  await decider.dispose();
});

test("createD1OmniDecider falls back to pinned defaults when config is absent", async () => {
  const c = fixture.cases[0];
  const calls = [];
  const decider = await createD1OmniDecider(baseOptions({
    fetchImpl: async () => ({ ok: false, status: 404 }),
    sessionFactory: async () => batchSession(c, calls),
  }));
  assert.equal(decider.info.configSource, null);
  assert.equal(decider.info.maxLen, 896);
  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(calls.length, 1);
  assertAnswer(result.answers[0], c.batch.answers[0], "defaults");
  await decider.dispose();

  const seen = [];
  const restore = setOptionalFailureHook({ listener: (error) => seen.push(error) });
  try {
    const thrown = await createD1OmniDecider(baseOptions({
      fetchImpl: async () => {
        throw new Error("offline");
      },
      sessionFactory: async () => batchSession(c, []),
      maxLen: 0,
      batchSize: 0,
    }));
    assert.equal(thrown.info.configSource, null);
    assert.equal(thrown.info.maxLen, 896);
    const second = await thrown.decide(c.state, c.questionDefs);
    assert.equal(second.answers.length, 3);
    assert.equal(seen.length, 1);
    await thrown.dispose();
  } finally {
    restore();
  }

  const overridden = await createD1OmniDecider(baseOptions({
    sessionFactory: async () => batchSession(c, []),
    maxLen: 256,
  }));
  assert.equal(overridden.info.maxLen, 256);
  await overridden.dispose();
});

test("createD1OmniDecider tolerates a config without d1_omni fields", async () => {
  const c = fixture.cases[0];
  const decider = await createD1OmniDecider(baseOptions({
    fetchImpl: configFetch({}),
    sessionFactory: async () => batchSession(c, []),
  }));
  assert.match(decider.info.configSource, /config\.json$/);
  assert.equal(decider.info.maxLen, 896);
  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(result.answers.length, 3);
  await decider.dispose();
});

test("createD1OmniDecider reports a webgpu session-open fallback", async () => {
  const c = fixture.cases[0];
  const providers = [];
  const progress = [];
  const decider = await createD1OmniDecider(baseOptions({
    device: "webgpu",
    onProgress: (event) => progress.push(event),
    sessionFactory: async (url, options) => {
      providers.push(options.executionProviders);
      if (providers.length === 1) throw new Error("no gpu adapter");
      return batchSession(c, []);
    },
  }));
  assert.deepEqual(providers, [["webgpu", "wasm"], ["wasm"]]);
  assert.equal(decider.info.device, "wasm");
  assert.match(progress[0].phase, /retrying on wasm/);
  await decider.dispose();

  const autoProviders = [];
  const auto = await createD1OmniDecider(baseOptions({
    device: "auto",
    scope: { navigator: { gpu: {} } },
    sessionFactory: async () => {
      autoProviders.push(["webgpu", "wasm"]);
      return batchSession(c, []);
    },
  }));
  assert.deepEqual(autoProviders, [["webgpu", "wasm"]]);
  assert.equal(auto.info.device, "webgpu");
  await auto.dispose();

  const nullScope = await createD1OmniDecider(baseOptions({
    device: "auto",
    scope: null,
    sessionFactory: async () => batchSession(c, []),
  }));
  assert.equal(nullScope.info.device, "wasm");
  await nullScope.dispose();

  const globalScope = await createD1OmniDecider(baseOptions({
    device: "auto",
    sessionFactory: async () => batchSession(c, []),
  }));
  assert.equal(globalScope.info.device, "wasm");
  await globalScope.dispose();

  const silent = await createD1OmniDecider(baseOptions({
    device: "webgpu",
    sessionFactory: async (url, options) => {
      if (options.executionProviders[0] === "webgpu") throw { code: 1 };
      return batchSession(c, []);
    },
  }));
  assert.equal(silent.info.device, "wasm");
  await silent.dispose();

  const bare = await createD1OmniDecider(baseOptions({
    device: "webgpu",
    onProgress: () => {},
    sessionFactory: async (url, options) => {
      if (options.executionProviders[0] === "webgpu") throw undefined;
      return batchSession(c, []);
    },
  }));
  assert.equal(bare.info.device, "wasm");
  await bare.dispose();

  await assert.rejects(
    createD1OmniDecider(baseOptions({
      device: "wasm",
      sessionFactory: async () => {
        throw new Error("no wasm");
      },
    })),
    /no wasm/);
});

test("createD1OmniDecider rejects invalid graph output shapes", async () => {
  const c = fixture.cases[0];
  const runWith = (outputs) => createD1OmniDecider(baseOptions({
    sessionFactory: async () => ({ run: async () => outputs, release: async () => {} }),
  }));
  const logits = fixtureTensor(new Array(12).fill(0), [3, 4]);

  const badB = await runWith({ logits: fixtureTensor(new Array(8).fill(0), [2, 4]) });
  await assert.rejects(
    badB.decide(c.state, c.questionDefs), /invalid logits shape \[2,4\]/);

  const badK = await runWith({ logits: fixtureTensor(new Array(9).fill(0), [3, 3]) });
  await assert.rejects(
    badK.decide(c.state, c.questionDefs), /invalid logits shape \[3,3\]/);

  const badRank = await runWith({ logits: fixtureTensor(new Array(3).fill(0), [3]) });
  await assert.rejects(
    badRank.decide(c.state, c.questionDefs), /invalid logits shape \[3\]/);

  const noDims = await runWith({ logits: { data: [], dims: undefined } });
  await assert.rejects(
    noDims.decide(c.state, c.questionDefs), /invalid logits shape \[undefined\]/);

  const stringDims = await runWith({ logits: { data: [], dims: "bad" } });
  await assert.rejects(
    stringDims.decide(c.state, c.questionDefs), /invalid logits shape \[bad\]/);

  const missing = await runWith({});
  await assert.rejects(
    missing.decide(c.state, c.questionDefs), /did not return logits/);

  const fallback = await runWith({ scores: logits });
  assert.equal((await fallback.decide(c.state, c.questionDefs)).answers.length, 3);
});

test("createD1OmniDecider validates tokenizer special tokens", async () => {
  const tokenizerFor = (overrides, extra = {}) => ({
    AutoTokenizer: {
      from_pretrained: async () =>
        fakeTokenizer(fixtureEncoder(), { overrides, ...extra }),
    },
  });
  await assert.rejects(
    createD1OmniDecider(baseOptions({
      transformers: tokenizerFor({ "<|reserved_7|>": undefined }),
    })),
    /tokenizer has no <\|reserved_7\|> token/);
  await assert.rejects(
    createD1OmniDecider(baseOptions({
      transformers: tokenizerFor({ "<|mask|>": -1 }),
    })),
    /tokenizer has no <\|mask\|> token/);

  const c = fixture.cases[0];
  const fallbackDecider = await createD1OmniDecider(baseOptions({
    transformers: {
      AutoTokenizer: {
        from_pretrained: async () => fakeTokenizer(fixtureEncoder()),
      },
    },
    sessionFactory: async () => batchSession(c, []),
  }));
  assert.equal(fallbackDecider.info.family, "d1-omni");
  await fallbackDecider.dispose();

  await assert.rejects(
    createD1OmniDecider(baseOptions({
      transformers: tokenizerFor({ "<|startoftext|>": undefined }),
    })),
    /tokenizer has no <\|startoftext\|> token/);
  await assert.rejects(
    createD1OmniDecider(baseOptions({
      transformers: tokenizerFor({ "<|pad|>": undefined }, { bos: 1 }),
    })),
    /tokenizer has no <\|pad\|> token/);
});

test("createD1OmniDecider sets wasmPaths and reports a broken env", async () => {
  const c = fixture.cases[0];
  const ort = { Tensor, env: { wasm: {} } };
  const decider = await createD1OmniDecider(baseOptions({
    ort,
    wasmPaths: "custom/",
    sessionFactory: async () => batchSession(c, []),
  }));
  assert.equal(ort.env.wasm.wasmPaths, "custom/");
  await decider.dispose();

  const seen = [];
  const restore = setOptionalFailureHook({ listener: (error) => seen.push(error) });
  try {
    const broken = await createD1OmniDecider(baseOptions({
      ort: { Tensor, env: {} },
      wasmPaths: "custom/",
      sessionFactory: async () => batchSession(c, []),
    }));
    assert.equal(broken.info.family, "d1-omni");
    assert.equal(seen.length, 1);
    await broken.dispose();
  } finally {
    restore();
  }
});

test("createD1OmniDecider dispose swallows release errors", async () => {
  const c = fixture.cases[0];
  const session = batchSession(c, []);
  session.release = async () => {
    throw new Error("release failed");
  };
  const decider = await createD1OmniDecider(baseOptions({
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

  const noRelease = await createD1OmniDecider(baseOptions({
    sessionFactory: async () => ({ run: async () => ({}) }),
  }));
  await noRelease.dispose();
});

test("createD1OmniDecider serializes concurrent decide calls", async () => {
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
      const K = inputs.marker_pos.dims[1];
      return { logits: fixtureTensor(new Array(B * K).fill(0), [B, K]) };
    },
    release: async () => {},
  };
  const decider = await createD1OmniDecider(baseOptions({
    sessionFactory: async () => session,
  }));
  const [first, second] = await Promise.all([
    decider.decide(c.state, c.questionDefs),
    decider.decide(c.state, c.questionDefs),
  ]);
  assert.equal(maxActive, 1);
  assert.equal(first.answers.length, 3);
  assert.equal(second.answers.length, 3);
  await decider.dispose();
});

test("createD1OmniDecider uses the default session factory and external data", async () => {
  const c = fixture.cases[0];
  const opens = [];
  const external = new Uint8Array([5, 6]);
  const model = new Uint8Array([1, 2, 3, 4]);
  const ort = {
    Tensor,
    env: { wasm: {} },
    InferenceSession: {
      create: async (bytes, options) => {
        opens.push({ bytes, options });
        return batchSession(c, []);
      },
    },
  };
  const fetchImpl = async (url, init = {}) => {
    const target = String(url);
    if (target.endsWith("config.json")) {
      return { ok: true, json: async () => ({ max_length: 16384 }) };
    }
    if (init.method === "HEAD" && target.endsWith(".onnx_data")) {
      return { ok: true, status: 200 };
    }
    if (init.method === "HEAD") return { ok: false, status: 404 };
    if (target.endsWith(".onnx_data")) {
      return { ok: true, arrayBuffer: async () => external.buffer };
    }
    if (target.endsWith(".onnx")) {
      return { ok: true, arrayBuffer: async () => model.buffer };
    }
    throw new Error(`unexpected fetch ${target}`);
  };
  const decider = await createD1OmniDecider(baseOptions({
    ort, fetchImpl, onProgress: () => {},
  }));
  assert.equal(opens.length, 1);
  assert.deepEqual(Array.from(opens[0].bytes), [1, 2, 3, 4]);
  assert.deepEqual(opens[0].options.executionProviders, ["wasm"]);
  assert.equal(opens[0].options.externalData.length, 1);
  assert.equal(opens[0].options.externalData[0].path, "model_q4.onnx_data");
  assert.deepEqual(Array.from(opens[0].options.externalData[0].data), [5, 6]);
  const result = await decider.decide(c.state, c.questionDefs);
  assertAnswer(result.answers[0], c.batch.answers[0], "default factory");
  await decider.dispose();

  const noExternalOpens = [];
  const noExternal = await createD1OmniDecider(baseOptions({
    ort: {
      ...ort,
      InferenceSession: {
        create: async (bytes, options) => {
          noExternalOpens.push({ bytes, options });
          return batchSession(c, []);
        },
      },
    },
    fetchImpl: async (url, init = {}) => {
      const target = String(url);
      if (target.endsWith("config.json")) {
        return { ok: true, json: async () => ({}) };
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

test("createD1OmniDecider joins ids when decode throws", async () => {
  const c = fixture.cases[0];
  const decider = await createD1OmniDecider(baseOptions({
    transformers: {
      AutoTokenizer: {
        from_pretrained: async () => fakeTokenizer(fixtureEncoder(), {
          decode: () => {
            throw new Error("no decode");
          },
          bos: fixture.specialTokens.bos,
          pad: fixture.specialTokens.pad,
        }),
      },
    },
    sessionFactory: async () => batchSession(c, []),
  }));
  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(result.prompts[0], c.questions[0].ids.join(" "));
  await decider.dispose();
});

test("createD1OmniDecider renders a null state as JSON null", async () => {
  const c = fixture.cases[0];
  const calls = [];
  const encode = fixtureEncoder();
  const decider = await createD1OmniDecider(baseOptions({
    transformers: {
      AutoTokenizer: {
        from_pretrained: async () => fakeTokenizer(
          (text) => (text === "null" ? [99] : encode(text)),
          { bos: fixture.specialTokens.bos, pad: fixture.specialTokens.pad }),
      },
    },
    sessionFactory: async () => batchSession(c, calls),
  }));
  const result = await decider.decide(null, c.questionDefs);
  assert.equal(result.answers.length, 3);
  assert.equal(calls.length, 1);
  assert.ok(calls[0].input_ids.dims[1] > 0);
  await decider.dispose();
});

test("createD1OmniDecider lazily imports the optional runtimes", async () => {
  const c = fixture.cases[0];
  const ortDecider = await createD1OmniDecider({
    transformers: {
      AutoTokenizer: {
        from_pretrained: async () => fakeTokenizer(fixtureEncoder(), {
          bos: fixture.specialTokens.bos,
          pad: fixture.specialTokens.pad,
        }),
      },
    },
    device: "wasm",
    sessionFactory: async () => batchSession(c, []),
    fetchImpl: configFetch(),
  });
  const ortResult = await ortDecider.decide(c.state, c.questionDefs);
  assert.equal(ortResult.answers.length, 3);
  await ortDecider.dispose();

  const original = transformersModule.AutoTokenizer.from_pretrained;
  transformersModule.AutoTokenizer.from_pretrained = async () => fakeTokenizer(fixtureEncoder(), {
    bos: fixture.specialTokens.bos,
    pad: fixture.specialTokens.pad,
  });
  try {
    const tfDecider = await createD1OmniDecider({
      ort: { Tensor },
      device: "wasm",
      sessionFactory: async () => batchSession(c, []),
      fetchImpl: configFetch(),
    });
    const tfResult = await tfDecider.decide(c.state, c.questionDefs);
    assert.equal(tfResult.answers.length, 3);
    await tfDecider.dispose();
  } finally {
    transformersModule.AutoTokenizer.from_pretrained = original;
  }
});
