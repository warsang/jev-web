import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import {
  JPT_ANSWER,
  JPT_DEFAULT_FILE,
  JPT_DEFAULT_MODEL,
  JPT_DEFAULT_REVISION,
  JPT_DEFAULTS,
  JPT_INSTRUCTION,
  JPT_LETTERS,
  JPT_MAX_LEN,
  JPT_MAX_OPTIONS,
  JPT_TEMPERATURE,
  buildJptPrompt,
  createJptDecider,
  jptAnswersFromLogits,
  jptOptionLetters,
  jptQuestionDef,
  jptStateInputs,
  renderJptContent,
} from "../src/jpt.mjs";
import { jptConfidence } from "../src/jpt/protocol.mjs";
import { normalizeQuestions } from "../src/questions.mjs";
import { setOptionalFailureHook } from "../src/util.mjs";

const fixture = JSON.parse(readFileSync(
  fileURLToPath(new URL("./fixtures/jpt-protocol.json", import.meta.url)), "utf8"));

const byCase = (name) => fixture.cases.find((entry) => entry.name === name);

function product(dims) {
  return dims.reduce((total, dim) => total * dim, 1);
}

function inputsByName(specs) {
  return Object.fromEntries(specs.map((spec) => [spec.name, spec]));
}

function reshape(values, width) {
  return Array.from({ length: values.length / width }, (_, i) =>
    values.slice(i * width, (i + 1) * width));
}

function approx(actual, expected, tolerance, label) {
  assert.ok(Math.abs(actual - expected) <= tolerance,
    `${label}: ${actual} vs ${expected} (tolerance ${tolerance})`);
}

function assertAnswerClose(actual, expected, label) {
  assert.equal(actual.type, expected.type, `${label}: type`);
  const keys = Object.keys(expected.probabilities);
  assert.deepEqual(Object.keys(actual.probabilities), keys, `${label}: probability keys`);
  keys.forEach((key) => approx(actual.probabilities[key], expected.probabilities[key], 1e-4,
    `${label}: p(${key})`));
  approx(actual.confidence, expected.confidence, 1e-4, `${label}: confidence`);
  if (expected.type === "choice") {
    assert.equal(actual.choice, expected.choice, `${label}: choice`);
    assert.equal(actual.index, expected.index, `${label}: index`);
  } else if (expected.type === "noul") {
    approx(actual.noul, expected.noul, 1e-4, `${label}: noul`);
  } else {
    approx(actual.score, expected.score, 1e-4, `${label}: score`);
    assert.equal(actual.level, expected.level, `${label}: level`);
    assert.deepEqual(actual.legend, expected.legend, `${label}: legend`);
  }
}

class Tensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

function sparseLogits({ length, vocab, labelIds, optionLogits }) {
  const data = {};
  const offset = (length - 1) * vocab;
  optionLogits.forEach((value, i) => {
    data[offset + labelIds[i]] = value;
  });
  return { type: "float32", dims: [1, length, vocab], data };
}

function replayTokenizer() {
  const map = new Map();
  map.set(fixture.labelProbe.prompt, fixture.labelProbe.ids);
  for (const [label, id] of Object.entries(fixture.labelProbe.labelIds)) {
    map.set(`${fixture.labelProbe.prompt} ${label}`, [...fixture.labelProbe.ids, id]);
  }
  for (const entry of fixture.cases) {
    for (const question of entry.questions) {
      if (question.prompt) {
        map.set(question.prompt, question.ids);
        for (const [label, id] of Object.entries(fixture.labelProbe.labelIds)) {
          map.set(`${question.prompt} ${label}`, [...question.ids, id]);
        }
      }
    }
  }
  const seen = [];
  const tok = (text) => {
    const key = String(text);
    const ids = map.get(key);
    if (ids) {
      seen.push(key);
      return { input_ids: { data: BigInt64Array.from(ids, BigInt) } };
    }
    return {
      input_ids: {
        data: BigInt64Array.from(
          [...key].map((char) => (char.charCodeAt(0) % 90) + 10), BigInt),
      },
    };
  };
  tok.decode = (ids) => `tok:${Array.from(ids).length}`;
  tok.pad_token_id = 248044;
  return { tok, seen };
}

function fakeOrt() {
  return {
    Tensor,
    env: { wasm: {} },
    InferenceSession: { create: async () => { throw new Error("not configured"); } },
  };
}

async function makeDecider(options = {}) {
  const { tok } = replayTokenizer();
  const session = {
    inputMetadata: fixture.graph.inputs,
    run: async () => { throw new Error("run not configured"); },
    release: async () => {},
  };
  const decider = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => options.tokenizer ?? tok } },
    device: "wasm",
    sessionFactory: async () => session,
    fetchImpl: async () => ({ ok: false, status: 404 }),
    ...options.decider,
  });
  return { decider, session };
}

test("fixture sanity: pin, temperature, label probe and native reference", () => {
  assert.equal(fixture.model, JPT_DEFAULT_MODEL);
  assert.equal(fixture.model, "Ruurd/JPT-4B-ONNX");
  assert.equal(fixture.revision, JPT_DEFAULT_REVISION);
  assert.equal(fixture.revision, "9b92e7c2e2a767e447ae42aa99f99ff09dd3a042");
  assert.equal(fixture.file, JPT_DEFAULT_FILE);
  assert.equal(fixture.file, "model.browser.onnx");
  assert.equal(fixture.temperature, JPT_TEMPERATURE);
  assert.equal(fixture.temperature, 1.036);
  assert.equal(fixture.maxLen, JPT_MAX_LEN);
  assert.equal(fixture.maxLen, 8192);
  assert.equal(fixture.vocabSize, 248320);
  assert.equal(fixture.kvCacheDim, 256);
  assert.equal(JPT_LETTERS.length, JPT_MAX_OPTIONS);
  assert.equal(JPT_LETTERS[0], "A");
  assert.equal(JPT_LETTERS[25], "Z");
  assert.equal(JPT_LETTERS[26], "AA");
  assert.equal(fixture.labelProbe.prompt, buildJptPrompt("", { type: "noul" }));
  assert.equal(fixture.labelProbe.prompt.includes(JPT_INSTRUCTION), true);
  assert.equal(fixture.labelProbe.prompt.endsWith(JPT_ANSWER), true);
  assert.deepEqual(Object.keys(fixture.labelProbe.labelIds).slice(0, 5), ["A", "B", "C", "D", "E"]);
  assert.deepEqual(
    ["A", "B", "C"].map((label) => fixture.labelProbe.labelIds[label]),
    fixture.nativeValidation.labelIds);
});

test("renderJptContent follows the upstream render_value layout", () => {
  assert.equal(renderJptContent("hello"), "hello");
  assert.equal(renderJptContent("a\nb", 1), "  a\n  b");
  assert.equal(renderJptContent("a\n", 1), "  a");
  assert.equal(renderJptContent("", 1), "  ");
  assert.equal(renderJptContent(5), "5");
  assert.equal(renderJptContent(true), "True");
  assert.equal(renderJptContent(false), "False");
  assert.equal(renderJptContent(null), "None");
  assert.equal(renderJptContent(undefined), "None");
  assert.equal(renderJptContent(["x", "y\nz", ""]), "- x\n-\n  y\n  z\n- ");
  assert.equal(renderJptContent([{ a: 1 }]), "- a: 1");
  assert.equal(renderJptContent({ a: 1, b: true, c: null, d: undefined }),
    "a: 1\nb: True\nc: None\nd: None");
  assert.equal(renderJptContent({ nested: { f: "g" } }), "nested:\n  f: g");
  assert.equal(renderJptContent({ list: [1, 2] }), "list:\n  - 1\n  - 2");
  assert.equal(renderJptContent({ note: "one\ntwo" }), "note:\n  one\n  two");
  assert.equal(renderJptContent({ note: "one\n" }), "note:\n  one");
});

test("jptOptionLetters walks A..Z then AA..", () => {
  assert.deepEqual(jptOptionLetters(3), ["A", "B", "C"]);
  assert.equal(jptOptionLetters(255).length, 255);
  assert.equal(jptOptionLetters(255)[254], "IU");
  assert.throws(() => jptOptionLetters(0), /1\.\.255/);
  assert.throws(() => jptOptionLetters(256), /1\.\.255/);
  assert.throws(() => jptOptionLetters(1.5), /1\.\.255/);
});

test("jptQuestionDef mirrors the reference choice/noul/score layouts", () => {
  const choice = normalizeQuestions([{
    type: "choice",
    instructions: "What does the customer want?",
    options: ["refund", "track_order"],
    criteria: { refund: "Return the purchase price.", track_order: null },
  }])[0];
  assert.deepEqual(jptQuestionDef(choice), {
    type: "choice",
    head: "What does the customer want?",
    keys: ["refund", "track_order"],
    texts: ["\"refund\": Return the purchase price.", "\"track_order\""],
  });

  const noul = normalizeQuestions([{ type: "noul", instructions: "Is it true?" }])[0];
  assert.deepEqual(jptQuestionDef(noul), {
    type: "noul",
    head: "Is it true?",
    keys: ["true", "false"],
    texts: ["Yes: yes", "No: no"],
  });

  const described = normalizeQuestions([{
    type: "noul",
    instructions: "Fever?",
    criteria: { yes: "documented", no: "absent" },
  }])[0];
  assert.deepEqual(jptQuestionDef(described).texts, ["Yes: documented", "No: absent"]);

  const score = normalizeQuestions([{
    type: "score",
    instructions: "How bad?",
    options: ["lo", "mid", "hi"],
  }])[0];
  assert.deepEqual(jptQuestionDef(score), {
    type: "score",
    head: "How bad?",
    keys: ["0", "1", "2"],
    texts: ["0: lo", "1: mid", "2: hi"],
  });

  const defaults = jptQuestionDef({ type: "choice", options: ["a", "b"] });
  assert.equal(defaults.head, "Answer using the options below.");

  const objectDescription = jptQuestionDef({
    type: "choice",
    instructions: "Pick",
    options: ["a", "b"],
    criteria: { a: { note: "deep" } },
  });
  assert.deepEqual(objectDescription.texts, ["\"a\": note: deep", "\"b\""]);

  assert.throws(() => jptQuestionDef({ type: "rank" }), /unsupported question type rank/);
  assert.throws(() => jptQuestionDef({ type: "choice", options: ["only"] }), /needs 2 to 255/);
  assert.throws(() => jptQuestionDef({ type: "score", options: ["x"] }), /needs 2 to 255/);
  assert.throws(() => jptQuestionDef({
    type: "choice",
    options: Array.from({ length: 256 }, (_, i) => `opt ${i}`),
  }), /needs 2 to 255/);
});

test("buildJptPrompt reproduces every fixture prompt byte-for-byte", () => {
  for (const entry of fixture.cases) {
    const normalized = normalizeQuestions(entry.questionDefs);
    normalized.forEach((question, i) => {
      const built = buildJptPrompt(entry.state, question);
      const recorded = entry.questions[i];
      if (!recorded.prompt) {
        assert.ok(built.length > 0);
        return;
      }
      assert.equal(built, recorded.prompt, `${entry.name}[${i}]: prompt`);
    });
  }
  const refund = byCase("choice-3").questions[0];
  assert.equal(refund.prompt, fixture.nativeValidation.prompt);
  assert.deepEqual(refund.ids, fixture.nativeValidation.inputIds);
  assert.throws(() => buildJptPrompt("state", { type: "choice", options: ["a", "b", "c"] }, ["A", "B"]),
    /needs 1 to 2 option labels/);
});

test("jptStateInputs builds the MRotary text state the export expects", () => {
  for (const entry of fixture.cases) {
    for (const question of entry.questions) {
      if (!question.ids) continue;
      const specs = inputsByName(jptStateInputs(fixture.graph.inputs, {
        ids: question.ids, dims: { kv_cache_dim: fixture.kvCacheDim },
      }));
      assert.equal(Object.keys(specs).length, fixture.graph.inputs.length);
      assert.deepEqual(specs.input_ids.dims, [1, question.ids.length]);
      assert.deepEqual(Array.from(specs.input_ids.data, Number), question.ids);
      assert.equal(specs.position_ids.type, "int64");
      assert.deepEqual(specs.position_ids.dims, [3, 1, question.ids.length]);
      assert.deepEqual(
        reshape(Array.from(specs.position_ids.data, Number), question.ids.length),
        question.positionIds);
      assert.equal(specs.seqlens_k.type, "int32");
      assert.deepEqual(Array.from(specs.seqlens_k.data), [question.ids.length - 1]);
      assert.deepEqual(Array.from(specs.total_sequence_length.data), [question.ids.length]);
      assert.deepEqual(specs["past_key_values.3.key"].dims, [1, 4, 0, 256]);
      assert.equal(specs["past_key_values.3.key"].type, "float16");
      assert.equal(specs["past_key_values.3.key"].data.length, 0);
      assert.deepEqual(specs["past.0.conv"].dims, [1, 8192, 3]);
      assert.equal(specs["past.0.conv"].data.length, product([1, 8192, 3]));
      assert.deepEqual(specs["past.0.recurrent"].dims, [1, 32, 128, 128]);
    }
  }

  const asMap = Object.fromEntries(fixture.graph.inputs.map((input) =>
    [input.name, { type: input.type, dims: input.shape }]));
  const fromMap = jptStateInputs(asMap, { ids: [4, 5, 6], dims: { kv_cache_dim: 256 } });
  assert.deepEqual(fromMap.map((spec) => spec.name), fixture.graph.inputs.map((input) => input.name));
  assert.deepEqual(Array.from(fromMap[0].data, Number), [4, 5, 6]);

  assert.throws(() => jptStateInputs(fixture.graph.inputs, { ids: [] }), /ids must be a non-empty array/);
  assert.throws(() => jptStateInputs(fixture.graph.inputs, { ids: [1], batchSize: 0 }),
    /batchSize must be a positive integer/);
  assert.throws(() => jptStateInputs(null), /ids must be a non-empty array/);
  assert.throws(() => jptStateInputs(null, { ids: [1] }), /no input metadata/);
  assert.throws(() => jptStateInputs([{ shape: [1] }], { ids: [1] }), /has no name/);
  assert.throws(() => jptStateInputs([{ name: "input_ids" }], { ids: [1] }), /has no shape metadata/);
  assert.throws(() => jptStateInputs([{ name: "attention_mask", shape: [1, 1] }], { ids: [1] }),
    /unexpected graph input attention_mask/);
  assert.throws(() => jptStateInputs([{ name: "input_ids", shape: [1, 2] }], { ids: [1] }),
    /does not fit 1 tokens/);
  assert.throws(() => jptStateInputs(
    [{ name: "past_key_values.3.key", type: "float16", shape: ["batch_size", 4, "past_sequence_length", "kv_cache_dim"] }],
    { ids: [1] }), /cannot resolve the graph input dimension "kv_cache_dim"/);
  assert.throws(() => jptStateInputs(
    [{ name: "position_ids", type: "int64", shape: [2, "batch_size", "sequence_length"] }],
    { ids: [1, 2, 3] }), /position_ids needs 9 values/);

  const untyped = jptStateInputs([
    { name: "input_ids", shape: ["batch_size", "sequence_length"] },
    { name: "position_ids", shape: [3, "batch_size", "sequence_length"] },
    { name: "seqlens_k", shape: [1] },
    { name: "total_sequence_length", shape: [] },
    { name: "past.2.conv", shape: ["batch_size", 2] },
    { name: "past.3.recurrent", type: "tensor(float)", shape: ["batch_size", 1] },
    { name: "past.4.conv", type: "float64", shape: ["batch_size", 1] },
  ], { ids: [1, 2] });
  assert.deepEqual(Object.fromEntries(untyped.map((spec) => [spec.name, spec.type])), {
    input_ids: "int64",
    position_ids: "int64",
    seqlens_k: "int32",
    total_sequence_length: "int32",
    "past.2.conv": "float16",
    "past.3.recurrent": "float32",
    "past.4.conv": "float32",
  });

  const typed = jptStateInputs([
    { name: "input_ids", type: "int64", shape: ["batch_size", "sequence_length"] },
    { name: "position_ids", type: "int64", shape: [3, "batch_size", "sequence_length"] },
    { name: "seqlens_k", type: "int32", shape: [1] },
    { name: "total_sequence_length", type: "int32", shape: [] },
    { name: "past_key_values.0.key", type: "int8", shape: ["batch_size", 1, "past_sequence_length", 1] },
    { name: "past_key_values.1.key", type: "uint8", shape: ["batch_size", 1, "past_sequence_length", 1] },
    { name: "past_key_values.2.key", type: "bool", shape: ["batch_size", 1, "past_sequence_length", 1] },
    { name: "past_key_values.3.key", type: "float32", shape: ["batch_size", 1, "past_sequence_length", 1] },
    { name: "past.0.conv", type: "int64", shape: ["batch_size", 2] },
    { name: "past.1.conv", type: "int32", shape: ["batch_size", 2] },
  ], { ids: [1, 2] });
  const types = Object.fromEntries(typed.map((spec) => [spec.name, spec.type]));
  assert.deepEqual(types, {
    input_ids: "int64",
    position_ids: "int64",
    seqlens_k: "int32",
    total_sequence_length: "int32",
    "past_key_values.0.key": "int8",
    "past_key_values.1.key": "uint8",
    "past_key_values.2.key": "bool",
    "past_key_values.3.key": "float32",
    "past.0.conv": "int64",
    "past.1.conv": "int32",
  });
  assert.deepEqual(typed.find((spec) => spec.name === "total_sequence_length").dims, []);
});

test("jptAnswersFromLogits decodes the recorded graph readout", () => {
  for (const entry of fixture.cases) {
    const runnable = entry.questions.filter((question) => question.ids);
    if (runnable.length === 0) continue;
    const normalized = normalizeQuestions(entry.questionDefs);
    const answers = jptAnswersFromLogits({
      logits: runnable.map((question) => question.optionLogits),
      questions: normalized,
      temperature: fixture.temperature,
    });
    answers.forEach((answer, i) => assertAnswerClose(answer, runnable[i].answer, `${entry.name}[${i}]`));
  }

  const native = jptAnswersFromLogits({
    logits: [fixture.nativeValidation.logits],
    questions: [normalizeQuestions([byCase("choice-3").questionDefs[0]])[0]],
    temperature: fixture.temperature,
  })[0];
  Object.values(native.probabilities).forEach((value, i) => {
    approx(value, fixture.nativeValidation.scores[i], 0.01, `native validation score ${i}`);
  });

  const cold = jptAnswersFromLogits({
    logits: [[0, 0]], questions: [{ type: "noul", instructions: "?" }],
  })[0];
  assert.equal(cold.noul, 0.5);
  assert.equal(cold.confidence, 0.5);

  const hot = jptAnswersFromLogits({
    logits: [[2, 0]], questions: [{ type: "noul", instructions: "?" }], temperature: 2,
  })[0];
  assert.ok(hot.noul > 0.5);

  const score = jptAnswersFromLogits({
    logits: [[0, 5, 0]], questions: [{ type: "score", instructions: "?", options: ["a", "b", "c"] }],
  })[0];
  assert.equal(score.level, 1);
  assert.deepEqual(score.legend, { 0: "a", 1: "b", 2: "c" });
  assert.deepEqual(Object.keys(score.probabilities), ["0", "1", "2"]);

  assert.throws(() => jptAnswersFromLogits({ logits: null, questions: [] }), /logits must be an array/);
  assert.throws(() => jptAnswersFromLogits({
    logits: [], questions: [{ type: "noul", instructions: "?" }],
  }), /got 0 logit rows for 1 questions/);
  assert.throws(() => jptAnswersFromLogits({
    logits: [null], questions: [{ type: "noul", instructions: "?" }],
  }), /has no logit row/);
  assert.throws(() => jptAnswersFromLogits({
    logits: [[1]], questions: [{ type: "noul", instructions: "?" }],
  }), /has 1 logits for 2 options/);
});

test("jptConfidence is 0 for uniform and 1 for a point mass", () => {
  assert.equal(jptConfidence([1, 0]), 1);
  assert.equal(jptConfidence([0.5, 0.5]), 0);
  assert.equal(jptConfidence([0.25, 0.25, 0.25, 0.25]), 0);
  assert.equal(jptConfidence([1]), 1);
});

test("decide replays the recorded graph readout through a mock session", async () => {
  const entry = byCase("choice-3");
  const { tok } = replayTokenizer();
  let index = 0;
  const feeds = [];
  const decider = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "wasm",
    sessionFactory: async () => ({
      inputMetadata: fixture.graph.inputs,
      run: async (inputs) => {
        const question = entry.questions[index++];
        feeds.push(inputs);
        return {
          logits: sparseLogits({
            length: question.ids.length,
            vocab: fixture.vocabSize,
            labelIds: question.labelIds,
            optionLogits: question.optionLogits,
          }),
        };
      },
      release: async () => {},
    }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  assert.equal(decider.info.family, "jpt");
  assert.equal(decider.info.model, fixture.model);
  assert.equal(decider.info.revision, fixture.revision);
  assert.equal(decider.info.file, fixture.file);
  assert.equal(decider.info.device, "wasm");
  assert.equal(decider.info.maxLen, fixture.maxLen);
  assert.equal(decider.info.temperature, fixture.temperature);
  assert.equal(decider.info.configSource, null);

  const result = await decider.decide(entry.state, entry.questionDefs);
  const question = entry.questions[0];
  assert.equal(result.truncated, false);
  assert.equal(result.length, question.ids.length);
  assert.equal(result.prompts.length, 1);
  assert.ok(result.timings.totalMs >= 0);
  assert.ok(result.timings.runMs >= 0);
  assertAnswerClose(result.answers[0], question.answer, "replay");

  assert.equal(feeds.length, 1);
  assert.deepEqual(feeds[0].input_ids.dims, [1, question.ids.length]);
  assert.deepEqual(Array.from(feeds[0].input_ids.data, Number), question.ids);
  assert.deepEqual(feeds[0].position_ids.dims, [3, 1, question.ids.length]);
  assert.equal(feeds[0].seqlens_k.data[0], question.ids.length - 1);
  assert.equal(feeds[0].total_sequence_length.data[0], question.ids.length);
  assert.deepEqual(feeds[0]["past_key_values.3.key"].dims, [1, 4, 0, 256]);
  assert.equal(feeds[0]["past_key_values.3.key"].type, "float16");
  assert.ok(feeds[0]["past.0.conv"].data instanceof Uint16Array);
  await decider.dispose();
});

test("decide replays the noul, score and unicode cases", async () => {
  for (const name of ["noul", "score-4", "unicode-state"]) {
    const entry = byCase(name);
    const { tok } = replayTokenizer();
    let index = 0;
    const decider = await createJptDecider({
      ort: fakeOrt(),
      transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
      device: "wasm",
      sessionFactory: async () => ({
        inputMetadata: fixture.graph.inputs,
        run: async () => {
          const question = entry.questions[index++];
          return {
            logits: sparseLogits({
              length: question.ids.length,
              vocab: fixture.vocabSize,
              labelIds: question.labelIds,
              optionLogits: question.optionLogits,
            }),
          };
        },
        release: async () => {},
      }),
      fetchImpl: async () => ({ ok: false, status: 404 }),
    });
    const result = await decider.decide(entry.state, entry.questionDefs);
    assertAnswerClose(result.answers[0], entry.questions[0].answer, name);
    assert.equal(result.length, entry.questions[0].ids.length);
    await decider.dispose();
  }
});

test("decide widens the label-token probe only as options grow", async () => {
  const { tok, seen } = replayTokenizer();
  const decider = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "wasm",
    sessionFactory: async () => ({
      inputMetadata: fixture.graph.inputs,
      run: async (feeds) => ({
        logits: sparseLogits({
          length: feeds.input_ids.dims[1],
          vocab: fixture.vocabSize,
          labelIds: [
            fixture.labelProbe.labelIds.A,
            fixture.labelProbe.labelIds.B,
            fixture.labelProbe.labelIds.C,
          ],
          optionLogits: [1, 0, 0],
        }),
      }),
      release: async () => {},
    }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  await decider.decide("state", [{ type: "noul", instructions: "Is it true?" }]);
  assert.equal(seen.includes(`${fixture.labelProbe.prompt} C`), false,
    "a two-option question probes only A and B");
  await decider.decide("state", [{
    type: "choice", instructions: "Pick", options: ["a", "b", "c"],
  }]);
  assert.equal(seen.includes(`${fixture.labelProbe.prompt} C`), true);
  await decider.dispose();
});

test("decide refuses over-long prompts without truncating", async () => {
  const entry = byCase("choice-3");
  const short = await makeDecider({ decider: { maxLen: 10 } });
  await assert.rejects(
    short.decider.decide(entry.state, entry.questionDefs),
    /over the maximum context length of 10 tokens; nothing is truncated/);
  await short.decider.dispose();

  const overlong = byCase("overlong-refusal");
  assert.equal(overlong.questions[0].requiredLength > JPT_MAX_LEN, true);
  const tokenizer = (text) => ({
    input_ids: {
      data: BigInt64Array.from(
        String(text).includes("The package arrived broken.")
          ? new Array(overlong.questions[0].requiredLength).fill(7)
          : [...String(text)].map((char) => (char.charCodeAt(0) % 90) + 10),
        BigInt),
    },
  });
  tokenizer.decode = () => "decoded";
  tokenizer.pad_token_id = 0;
  const longDecider = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => tokenizer } },
    device: "wasm",
    sessionFactory: async () => ({
      inputMetadata: fixture.graph.inputs,
      run: async () => ({ logits: { type: "float32", dims: [1, 1, 2], data: [0, 0] } }),
      release: async () => {},
    }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  await assert.rejects(
    longDecider.decide(overlong.state, overlong.questionDefs),
    new RegExp(`over the maximum context length of ${JPT_MAX_LEN} tokens; nothing is truncated`));
  await longDecider.dispose();
});

test("decide validates the logits shape and the option token ids", async () => {
  const { tok } = replayTokenizer();
  const ids = byCase("choice-3").questions[0].ids;
  const length = ids.length;
  const vocab = fixture.vocabSize;
  const logits = (dims, data = {}) => ({ logits: { type: "float32", dims, data } });

  const cases = [
    { out: logits([length, vocab]), error: /invalid logits shape/ },
    { out: logits([2, length, vocab]), error: /invalid logits shape/ },
    { out: logits([1, length - 1, vocab]), error: /invalid logits shape/ },
    { out: logits([1, length, 0]), error: /invalid logits shape/ },
    { out: { logits: { type: "float32", data: [] } }, error: /invalid logits shape \[\]/ },
    { out: {}, error: /did not return logits/ },
    { out: logits([1, length, 10]), error: /outside the 10-token vocabulary/ },
  ];
  for (const { out, error } of cases) {
    const decider = await createJptDecider({
      ort: fakeOrt(),
      transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
      device: "wasm",
      sessionFactory: async () => ({
        inputMetadata: fixture.graph.inputs,
        run: async () => out,
        release: async () => {},
      }),
      fetchImpl: async () => ({ ok: false, status: 404 }),
    });
    await assert.rejects(
      decider.decide(byCase("choice-3").state, byCase("choice-3").questionDefs), error);
    await decider.dispose();
  }
});

test("decide reads float16 logits through the raw bit layout", async () => {
  const { tok } = replayTokenizer();
  const question = byCase("choice-3").questions[0];
  const softmaxT = (values, temperature) => {
    const max = Math.max(...values);
    const exps = values.map((value) => Math.exp((value - max) / temperature));
    const total = exps.reduce((sum, value) => sum + value, 0);
    return exps.map((value) => value / total);
  };
  const runWith = async (bits) => {
    const data = new Uint16Array(fixture.vocabSize * question.ids.length);
    const offset = (question.ids.length - 1) * fixture.vocabSize;
    bits.forEach((value, i) => {
      data[offset + question.labelIds[i]] = value;
    });
    const decider = await createJptDecider({
      ort: fakeOrt(),
      transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
      device: "wasm",
      sessionFactory: async () => ({
        inputMetadata: fixture.graph.inputs,
        run: async () => ({
          logits: { type: "float16", dims: [1, question.ids.length, fixture.vocabSize], data },
        }),
        release: async () => {},
      }),
      fetchImpl: async () => ({ ok: false, status: 404 }),
    });
    const result = await decider.decide(byCase("choice-3").state, byCase("choice-3").questionDefs);
    await decider.dispose();
    return Object.values(result.answers[0].probabilities);
  };

  const finite = await runWith([0xc800, 0x4400, 0x0001]);
  const expected = softmaxT([-8, 4, 5.960464477539063e-8], fixture.temperature);
  finite.forEach((value, i) => approx(value, expected[i], 1e-9, `float16 option ${i}`));

  const nonFinite = await runWith([0x7c00, 0x7e00, 0x0000]);
  assert.deepEqual(nonFinite, [0, 0, 1]);
});

test("the default session factory mounts every external shard", async () => {
  const { tok } = replayTokenizer();
  const question = byCase("choice-3").questions[0];
  const location = "model.onnx.data_000";
  const key = Uint8Array.from([0x0a, 0x08, ...new TextEncoder().encode("location"), 0x12]);
  const name = new TextEncoder().encode(location);
  const modelBytes = Uint8Array.from([...key, name.length, ...name]);
  const shard = Uint8Array.from([1, 2, 3]);
  const created = [];
  const requests = [];
  const progress = [];
  const ort = {
    Tensor,
    env: { wasm: {} },
    InferenceSession: {
      create: async (bytes, options) => {
        created.push({ bytes, options });
        return {
          inputMetadata: fixture.graph.inputs,
          run: async (feeds) => ({
            logits: sparseLogits({
              length: feeds.input_ids.dims[1],
              vocab: fixture.vocabSize,
              labelIds: question.labelIds,
              optionLogits: question.optionLogits,
            }),
          }),
          release: async () => {},
        };
      },
    },
  };
  const decider = await createJptDecider({
    ort,
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "wasm",
    fetchImpl: async (url) => {
      requests.push(String(url));
      if (String(url).endsWith("model.browser.onnx")) {
        return { ok: true, status: 200, arrayBuffer: async () => modelBytes.buffer };
      }
      if (String(url).endsWith(location)) {
        return { ok: true, status: 200, arrayBuffer: async () => shard.buffer };
      }
      return { ok: false, status: 404 };
    },
    onProgress: (event) => progress.push(event),
  });
  assert.equal(created.length, 1);
  assert.equal(created[0].bytes.length, modelBytes.length);
  assert.deepEqual(created[0].options.executionProviders, ["wasm"]);
  assert.deepEqual(created[0].options.externalData.map((file) => file.path), [location]);
  assert.deepEqual(Array.from(created[0].options.externalData[0].data), [1, 2, 3]);
  assert.ok(requests.some((url) => url.endsWith("model.browser.onnx")));
  assert.ok(requests.some((url) => url.endsWith(location)));
  assert.ok(progress.length > 0);
  const result = await decider.decide(byCase("choice-3").state, byCase("choice-3").questionDefs);
  assertAnswerClose(result.answers[0], question.answer, "default factory");
  await decider.dispose();

  const plainBytes = Uint8Array.from([0x0a, 0x08, 0x01, 0x02]);
  const plain = [];
  const noShards = await createJptDecider({
    ort: {
      Tensor,
      env: { wasm: {} },
      InferenceSession: {
        create: async (bytes, options) => {
          plain.push(options);
          return { inputMetadata: fixture.graph.inputs, run: async () => ({}), release: async () => {} };
        },
      },
    },
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "wasm",
    fetchImpl: async (url) => (String(url).endsWith("model.browser.onnx")
      ? { ok: true, status: 200, arrayBuffer: async () => plainBytes.buffer }
      : { ok: false, status: 404 }),
  });
  assert.equal(noShards.info.family, "jpt");
  assert.equal("externalData" in plain[0], false);
  await noShards.dispose();
});

test("the default session factory falls back from webgpu to wasm", async () => {
  const { tok } = replayTokenizer();
  const attempts = [];
  const progress = [];
  const decider = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "webgpu",
    onProgress: (event) => progress.push(event),
    sessionFactory: async (url, options) => {
      attempts.push(options);
      if (attempts.length === 1) throw new Error("webgpu adapter missing");
      return { inputMetadata: fixture.graph.inputs, run: async () => ({}), release: async () => {} };
    },
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  assert.equal(attempts.length, 2);
  assert.deepEqual(attempts[0].executionProviders, ["webgpu", "wasm"]);
  assert.deepEqual(attempts[1].executionProviders, ["wasm"]);
  assert.equal(decider.info.device, "wasm");
  assert.match(progress[0].phase, /webgpu unavailable \(webgpu adapter missing\)/);
  await decider.dispose();

  const progressless = [];
  const opaque = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "webgpu",
    onProgress: (event) => progressless.push(event),
    sessionFactory: async (url, options) => {
      if (progressless.length === 0) throw { code: "no-adapter" };
      return { inputMetadata: fixture.graph.inputs, run: async () => ({}), release: async () => {} };
    },
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  assert.match(progressless[0].phase, /webgpu unavailable \(\[object Object\]\)/);
  await opaque.dispose();
});

test("device auto follows navigator.gpu and wasm failures propagate", async () => {
  const { tok } = replayTokenizer();
  const attempts = [];
  const gpu = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "auto",
    scope: { navigator: { gpu: {} } },
    sessionFactory: async (url, options) => {
      attempts.push(options);
      if (attempts.length === 1) throw new Error("no device");
      return { inputMetadata: fixture.graph.inputs, run: async () => ({}), release: async () => {} };
    },
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  assert.deepEqual(attempts[0].executionProviders, ["webgpu", "wasm"]);
  assert.equal(gpu.info.device, "wasm");
  await gpu.dispose();

  const wasmAttempts = [];
  const wasm = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "auto",
    scope: {},
    sessionFactory: async (url, options) => {
      wasmAttempts.push(options);
      return { inputMetadata: fixture.graph.inputs, run: async () => ({}), release: async () => {} };
    },
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  assert.deepEqual(wasmAttempts[0].executionProviders, ["wasm"]);
  assert.equal(wasm.info.device, "wasm");
  await wasm.dispose();

  const failing = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "wasm",
    sessionFactory: async () => { throw new Error("load failed"); },
    fetchImpl: async () => ({ ok: false, status: 404 }),
  }).then(() => null, (error) => error);
  assert.match(String(failing), /load failed/);

  const badOrt = { Tensor, env: {}, InferenceSession: { create: async () => ({}) } };
  const bad = await createJptDecider({
    ort: badOrt,
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "wasm",
    wasmPaths: "/wasm/",
    sessionFactory: async () => ({ inputMetadata: [], run: async () => ({}), release: async () => {} }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  assert.equal(bad.info.family, "jpt");
  await bad.dispose();
});

test("config.json supplies the kv-cache head dim and temperature", async () => {
  const { tok } = replayTokenizer();
  const config = { text_config: { head_dim: 128 }, temperature: 1.5 };
  const decider = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "wasm",
    sessionFactory: async () => ({
      inputMetadata: fixture.graph.inputs,
      run: async (feeds) => ({
        logits: sparseLogits({
          length: feeds.input_ids.dims[1],
          vocab: fixture.vocabSize,
          labelIds: [fixture.labelProbe.labelIds.A, fixture.labelProbe.labelIds.B],
          optionLogits: [1, 0],
        }),
      }),
      release: async () => {},
    }),
    fetchImpl: async (url) => (String(url).endsWith("config.json")
      ? { ok: true, status: 200, json: async () => config }
      : { ok: false, status: 404 }),
  });
  assert.equal(decider.info.temperature, 1.5);
  assert.match(decider.info.configSource, /config\.json$/);
  assert.equal(decider.info.maxLen, JPT_DEFAULTS.maxLen);
  const result = await decider.decide("state", [{ type: "noul", instructions: "?" }]);
  assert.equal(result.answers[0].type, "noul");
  await decider.dispose();

  const overrides = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "wasm",
    temperature: 0.5,
    maxLen: 64,
    sessionFactory: async () => ({ inputMetadata: fixture.graph.inputs, run: async () => ({}), release: async () => {} }),
    fetchImpl: async () => ({ ok: true, status: 200, json: async () => config }),
  });
  assert.equal(overrides.info.temperature, 0.5);
  assert.equal(overrides.info.maxLen, 64);
  await overrides.dispose();
});

test("a config fetch failure is reported and the defaults hold", async () => {
  const { tok } = replayTokenizer();
  const failures = [];
  const restore = setOptionalFailureHook({ enabled: true, listener: (error) => failures.push(error) });
  try {
    const decider = await createJptDecider({
      ort: fakeOrt(),
      transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
      device: "wasm",
      sessionFactory: async () => ({ inputMetadata: fixture.graph.inputs, run: async () => ({}), release: async () => {} }),
      fetchImpl: async () => { throw new Error("offline"); },
    });
    assert.equal(decider.info.temperature, JPT_TEMPERATURE);
    assert.equal(decider.info.maxLen, JPT_MAX_LEN);
    assert.equal(decider.info.configSource, null);
    await decider.dispose();
  } finally {
    restore();
  }
  assert.equal(failures.length, 1);
  assert.match(String(failures[0]), /offline/);
});

test("decide serializes concurrent callers", async () => {
  const { tok } = replayTokenizer();
  const order = [];
  const decider = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "wasm",
    sessionFactory: async () => ({
      inputMetadata: fixture.graph.inputs,
      run: async (feeds) => {
        order.push("start");
        await new Promise((resolve) => { setTimeout(resolve, 1); });
        order.push("end");
        return {
          logits: sparseLogits({
            length: feeds.input_ids.dims[1],
            vocab: fixture.vocabSize,
            labelIds: [fixture.labelProbe.labelIds.A, fixture.labelProbe.labelIds.B],
            optionLogits: [1, 0],
          }),
        };
      },
      release: async () => {},
    }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  const question = { type: "noul", instructions: "Is it true?" };
  const [first, second] = await Promise.all([
    decider.decide("a", [question]),
    decider.decide("b", [question]),
  ]);
  assert.equal(first.answers.length, 1);
  assert.equal(second.answers.length, 1);
  assert.deepEqual(order, ["start", "end", "start", "end"]);
  await decider.dispose();
});

test("a label token that spans several ids is refused", async () => {
  const { tok } = replayTokenizer();
  const burst = (ids) => ({ input_ids: { data: BigInt64Array.from(ids, BigInt) } });
  const broken = (text) => {
    const prompt = String(text);
    if (prompt === fixture.labelProbe.prompt) return burst(fixture.labelProbe.ids);
    if (prompt === `${fixture.labelProbe.prompt} A`) return burst(fixture.labelProbe.ids);
    return tok(text);
  };
  broken.decode = tok.decode;
  broken.pad_token_id = 0;
  const decider = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => broken } },
    device: "wasm",
    sessionFactory: async () => ({
      inputMetadata: fixture.graph.inputs,
      run: async (feeds) => ({
        logits: sparseLogits({
          length: feeds.input_ids.dims[1],
          vocab: fixture.vocabSize,
          labelIds: [],
          optionLogits: [],
        }),
      }),
      release: async () => {},
    }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  await assert.rejects(
    decider.decide("state", [{ type: "noul", instructions: "Is it true?" }]),
    /is not one token after the answer marker/);
  await decider.dispose();
});

test("prompts fall back to the raw ids when decode is unavailable", async () => {
  const entry = byCase("choice-3");
  const { tok } = replayTokenizer();
  const noDecode = (text) => tok(text);
  noDecode.decode = () => { throw new Error("no decoder"); };
  noDecode.pad_token_id = 0;
  const decider = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => noDecode } },
    device: "wasm",
    sessionFactory: async () => ({
      inputMetadata: fixture.graph.inputs,
      run: async (feeds) => ({
        logits: sparseLogits({
          length: feeds.input_ids.dims[1],
          vocab: fixture.vocabSize,
          labelIds: entry.questions[0].labelIds,
          optionLogits: entry.questions[0].optionLogits,
        }),
      }),
      release: async () => {},
    }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  const result = await decider.decide(entry.state, entry.questionDefs);
  assert.equal(result.prompts[0], entry.questions[0].ids.join(" "));
  await decider.dispose();
});

test("the runtime imports onnxruntime-web when ort is not injected", async () => {
  const { tok } = replayTokenizer();
  const decider = await createJptDecider({
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "wasm",
    sessionFactory: async () => ({
      inputMetadata: fixture.graph.inputs, run: async () => ({}), release: async () => {},
    }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  assert.equal(decider.info.family, "jpt");
  await decider.dispose();
});

test("dispose releases defensively", async () => {
  const { tok } = replayTokenizer();
  let released = 0;
  const decider = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "wasm",
    sessionFactory: async () => ({
      inputMetadata: fixture.graph.inputs,
      run: async () => ({}),
      release: async () => { released++; throw new Error("already gone"); },
    }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  await decider.dispose();
  assert.equal(released, 1);

  const bare = await createJptDecider({
    ort: fakeOrt(),
    transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
    device: "wasm",
    sessionFactory: async () => ({ inputMetadata: fixture.graph.inputs, run: async () => ({}) }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });
  await bare.dispose();
});
