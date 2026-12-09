import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import {
  DECISIONTUNE_DEFAULTS,
  DECISIONTUNE_DEFAULT_FILE,
  DECISIONTUNE_DEFAULT_MODEL,
  DECISIONTUNE_DEFAULT_REVISION,
  DECISIONTUNE_MAX_LEN,
  DECISIONTUNE_SPECIAL_TOKENS,
  cleanDecisionTuneText,
  createDecisionTuneDecider,
  decisionTuneAnswersFromLogits,
  encodeDecisionTuneQuestion,
  renderDecisionTuneContent,
  renderDecisionTuneOption,
  renderDecisionTuneState,
} from "../src/decisiontune.mjs";
import { normalizeQuestions } from "../src/questions.mjs";

const fixture = JSON.parse(readFileSync(
  fileURLToPath(new URL("./fixtures/decisiontune-protocol.json", import.meta.url)), "utf8"));

class Tensor {
  constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
}

function fixtureEncoder() {
  const map = new Map(fixture.pieces.map(([text, ids]) => [text, ids]));
  return (text) => {
    if (text === "") return [];
    const ids = map.get(text);
    if (ids) return ids;
    throw new Error(`unexpected encode() input: ${JSON.stringify(text.slice(0, 80))}`);
  };
}

function tokenizer(encode = fixtureEncoder()) {
  const tok = (text) => ({
    input_ids: { data: BigInt64Array.from(encode(text), BigInt) },
  });
  tok.convert_tokens_to_ids = (token) => fixture.specialTokens[token.slice(1, -1).toLowerCase()];
  tok.decode = (ids) => `decoded:${Array.from(ids).join(" ")}`;
  return tok;
}

function logitsSession(c) {
  const calls = [];
  return {
    calls,
    run: async (inputs) => {
      calls.push(inputs);
      return { logits: new Tensor("float32", Float32Array.from(c.logits), [c.logits.length]) };
    },
    release: async () => {},
  };
}

async function deciderFor(c, { session, sessionFactory, device = "wasm", tok, opts = {} } = {}) {
  const resolved = session ?? logitsSession(c);
  const decider = await createDecisionTuneDecider({
    ort: { Tensor },
    transformers: {
      AutoTokenizer: { from_pretrained: async () => tok ?? tokenizer() },
    },
    device,
    sessionFactory: sessionFactory ?? (async () => resolved),
    ...opts,
  });
  return { decider, session: resolved };
}

function close(actual, expected, label) {
  assert.ok(
    Math.abs(Number(actual) - Number(expected)) <= 1e-4,
    `${label}: ${actual} != ${expected}`,
  );
}

function assertAnswer(actual, expected, label) {
  assert.equal(actual.type, expected.type, `${label}: type`);
  if (expected.type === "choice") {
    assert.equal(actual.choice, expected.choice, `${label}: choice`);
    assert.equal(actual.index, expected.index, `${label}: index`);
    close(actual.confidence, expected.confidence, `${label}: confidence`);
  } else if (expected.type === "noul") {
    close(actual.noul, expected.noul, `${label}: noul`);
    close(actual.confidence, expected.confidence, `${label}: confidence`);
  } else {
    close(actual.score, expected.score, `${label}: score`);
    assert.equal(actual.level, expected.level, `${label}: level`);
    assert.deepEqual(actual.legend, expected.legend, `${label}: legend`);
    close(actual.confidence, expected.confidence, `${label}: confidence`);
  }
  assert.deepEqual(
    Object.keys(actual.probabilities).sort(),
    Object.keys(expected.probabilities).sort(),
    `${label}: probability keys`,
  );
  for (const [key, value] of Object.entries(expected.probabilities)) {
    close(actual.probabilities[key], value, `${label}: p(${key})`);
  }
}

function softmax(logits) {
  const top = Math.max(...logits);
  const weights = logits.map((value) => Math.exp(value - top));
  const total = weights.reduce((a, b) => a + b, 0);
  return weights.map((value) => value / total);
}

test("fixture provenance: pinned files and real graph logits", () => {
  assert.equal(fixture.family, "decisiontune");
  assert.equal(fixture.model, DECISIONTUNE_DEFAULT_MODEL);
  assert.equal(fixture.revision, DECISIONTUNE_DEFAULT_REVISION);
  assert.equal(fixture.file, DECISIONTUNE_DEFAULT_FILE);
  assert.equal(fixture.maxLen, DECISIONTUNE_MAX_LEN);
  assert.equal(fixture.provenance.mode, "graph");
  assert.deepEqual(fixture.specialTokens, { cls: 50281, sep: 50282, mask: 50284 });
  assert.equal(fixture.cases.length, 5);
  for (const c of fixture.cases) {
    assert.equal(c.questionDefs.length, 1, `${c.name}: one question per forward`);
    assert.equal(c.logits.length, c.positions.length, `${c.name}: one logit per mask`);
    assert.equal(c.answers.length, 1, `${c.name}: one answer`);
    assert.ok(c.logitsShape.length === 1 && c.logitsShape[0] === c.logits.length,
      `${c.name}: graph logits are rank-1`);
  }
});

test("encodeDecisionTuneQuestion reproduces the reference layout", () => {
  for (const c of fixture.cases) {
    const record = encodeDecisionTuneQuestion({
      encode: fixtureEncoder(),
      state: c.state,
      question: normalizeQuestions(c.questionDefs)[0],
      clsId: fixture.specialTokens.cls,
      sepId: fixture.specialTokens.sep,
      maskId: fixture.specialTokens.mask,
      maxLen: fixture.maxLen,
    });
    assert.deepEqual(record.ids, c.ids, `${c.name}: ids`);
    assert.deepEqual(record.positions, c.positions, `${c.name}: positions`);
    assert.equal(record.length, c.length, `${c.name}: length`);
    assert.equal(record.stateText, c.stateText, `${c.name}: state text`);
    assert.deepEqual(record.optionTexts, c.optionTexts, `${c.name}: option text`);
  }
});

test("text rendering mirrors the reference engine", () => {
  assert.deepEqual(DECISIONTUNE_SPECIAL_TOKENS,
    ["[MASK]", "[CLS]", "[SEP]", "[PAD]", "[UNK]"]);
  assert.equal(cleanDecisionTuneText("[CLS]hi[SEP]"), " hi ");
  assert.equal(
    cleanDecisionTuneText("a [MASK] b [PAD] c [UNK] d"),
    "a   b   c   d",
  );
  assert.equal(renderDecisionTuneContent("as is"), "as is");
  assert.equal(renderDecisionTuneContent(3), "3");
  assert.equal(renderDecisionTuneContent({ b: 1, a: "x" }), '{"b":1,"a":"x"}');
  assert.equal(renderDecisionTuneState(null), "");
  assert.equal(renderDecisionTuneState("as is"), "as is");
  assert.equal(renderDecisionTuneState(3), "3");
  assert.equal(
    renderDecisionTuneState({ b: 1, a: "ünïcode ✓" }),
    "b: 1 | a: ünïcode ✓",
  );
  assert.equal(renderDecisionTuneState(["x", null, true]), '["x",null,true]');
  assert.equal(
    renderDecisionTuneState({ n: 5, ok: true, list: ["a"] }),
    'n: 5 | ok: true | list: ["a"]',
  );
  assert.equal(renderDecisionTuneOption("some_key", null), "some key");
  assert.equal(renderDecisionTuneOption("k", ""), "k");
  assert.equal(renderDecisionTuneOption("k", "  desc  "), "  desc  ");
  assert.equal(renderDecisionTuneOption("k", 0), "0");
  assert.equal(renderDecisionTuneOption("k", false), "false");
  assert.equal(renderDecisionTuneOption("k", { a: 1 }), '{"a":1}');
});

test("a sequence past the context limit is refused, not truncated", () => {
  assert.ok(fixture.overLong.length > fixture.maxLen);
  assert.throws(
    () => encodeDecisionTuneQuestion({
      encode: () => new Array(9000).fill(7),
      state: "x",
      question: normalizeQuestions([{
        type: "choice", instructions: "y", options: ["a", "b"],
      }])[0],
      clsId: fixture.specialTokens.cls,
      sepId: fixture.specialTokens.sep,
      maskId: fixture.specialTokens.mask,
      maxLen: fixture.maxLen,
    }),
    /exceeds the 8192-token context limit/,
  );
});

test("decisionTuneAnswersFromLogits decodes the reference probabilities", () => {
  const questions = fixture.cases.flatMap((c) => normalizeQuestions(c.questionDefs));
  const logits = fixture.cases.map((c) => c.logits);
  const answers = decisionTuneAnswersFromLogits({ logits, questions });
  answers.forEach((answer, i) => {
    const c = fixture.cases[i];
    assertAnswer(answer, c.answers[0], c.name);
  });
});

test("noul renders yes first and reports P(yes) from slot 0", () => {
  const c = fixture.cases.find((item) => item.name === "noul");
  const probs = softmax(c.logits);
  const [answer] = decisionTuneAnswersFromLogits({
    logits: [c.logits],
    questions: normalizeQuestions(c.questionDefs),
  });
  close(answer.noul, probs[0], "P(yes)");
  close(answer.probabilities.no, probs[1], "P(no)");
  close(answer.probabilities.yes, probs[0], "P(yes) keyed");
  assert.equal(c.optionTexts[0], "yes");
  assert.equal(c.optionTexts[1], "no");
});

test("decisionTuneAnswersFromLogits rejects a count mismatch", () => {
  const questions = normalizeQuestions([{
    type: "choice", instructions: "x", options: ["a", "b", "c"],
  }]);
  assert.throws(
    () => decisionTuneAnswersFromLogits({ logits: [[1, 2]], questions }),
    /3 options but 2 logits/,
  );
  assert.throws(
    () => decisionTuneAnswersFromLogits({ logits: [[]], questions }),
    /has no logits/,
  );
});

test("createDecisionTuneDecider replays the graph inputs and answers", async () => {
  for (const c of fixture.cases) {
    const { decider, session } = await deciderFor(c);
    assert.equal(decider.info.family, "decisiontune");
    assert.equal(decider.info.model, DECISIONTUNE_DEFAULT_MODEL);
    assert.equal(decider.info.revision, DECISIONTUNE_DEFAULT_REVISION);
    assert.equal(decider.info.file, DECISIONTUNE_DEFAULT_FILE);
    assert.equal(decider.info.device, "wasm");
    assert.equal(decider.info.maxLen, DECISIONTUNE_MAX_LEN);

    const result = await decider.decide(c.state, c.questionDefs);
    assert.equal(session.calls.length, 1, `${c.name}: one forward per question`);
    const call = session.calls[0];
    assert.deepEqual(Array.from(call.input_ids.data, Number), c.ids, `${c.name}: ids`);
    assert.deepEqual(call.input_ids.dims, [1, c.ids.length], `${c.name}: ids dims`);
    assert.deepEqual(Array.from(call.positions.data, Number), c.positions, `${c.name}: positions`);
    assert.deepEqual(call.positions.dims, [c.positions.length], `${c.name}: positions dims`);
    assert.deepEqual(Array.from(call.attention_mask.data, Number),
      c.ids.map(() => 1), `${c.name}: attention`);
    assert.deepEqual(call.attention_mask.dims, [1, c.ids.length], `${c.name}: attention dims`);

    assert.equal(result.truncated, false, `${c.name}: truncated`);
    assert.equal(result.length, c.length, `${c.name}: length`);
    assert.equal(result.prompts.length, 1, `${c.name}: one audited prompt`);
    assert.equal(result.prompts[0], `decoded:${c.ids.join(" ")}`);
    assert.ok(result.timings.totalMs >= 0 && result.timings.runMs >= 0);
    assertAnswer(result.answers[0], c.answers[0], `${c.name}: decide`);
    await decider.dispose();
  }
});

test("createDecisionTuneDecider falls back to the first output key", async () => {
  const c = fixture.cases[0];
  const session = {
    run: async () => ({
      scores: new Tensor("float32", Float32Array.from(c.logits), [c.logits.length]),
    }),
    release: async () => {},
  };
  const { decider } = await deciderFor(c, { session });
  const result = await decider.decide(c.state, c.questionDefs);
  assertAnswer(result.answers[0], c.answers[0], "fallback output");
  await decider.dispose();
});

test("createDecisionTuneDecider rejects an invalid logits shape", async () => {
  const c = fixture.cases[0];
  const session = {
    run: async () => ({
      logits: new Tensor("float32", new Float32Array(c.logits), [1, c.logits.length]),
    }),
    release: async () => {},
  };
  const { decider } = await deciderFor(c, { session });
  await assert.rejects(
    () => decider.decide(c.state, c.questionDefs),
    /invalid logits shape \[1,\d+\]/,
  );
  await decider.dispose();
});

test("createDecisionTuneDecider falls back from webgpu to wasm once", async () => {
  const c = fixture.cases[0];
  const session = logitsSession(c);
  const providers = [];
  const phases = [];
  const { decider } = await deciderFor(c, {
    device: "webgpu",
    opts: { onProgress: (progress) => phases.push(progress) },
    sessionFactory: async (url, options) => {
      providers.push(options.executionProviders);
      if (options.executionProviders[0] === "webgpu") throw new Error("no adapter");
      return session;
    },
  });
  assert.deepEqual(providers, [["webgpu", "wasm"], ["wasm"]]);
  assert.equal(decider.info.device, "wasm");
  assert.match(phases[0].phase, /webgpu unavailable \(no adapter\) — retrying on wasm/);
  await decider.dispose();
});

test("createDecisionTuneDecider resolves auto device from scope", async () => {
  const c = fixture.cases[0];
  const providers = [];
  const { decider } = await deciderFor(c, {
    device: "auto",
    opts: {
      scope: { navigator: { gpu: {} } },
      wasmPaths: "/wasm/",
      ort: { Tensor, env: { wasm: {} } },
      sessionFactory: async (url, options) => {
        providers.push(options.executionProviders);
        return logitsSession(c);
      },
    },
  });
  assert.deepEqual(providers, [["webgpu", "wasm"]]);
  assert.equal(decider.info.device, "webgpu");
  assert.equal(decider.info.maxLen, DECISIONTUNE_DEFAULTS.maxLen);
  await decider.dispose();
});

test("decide serializes concurrent callers", async () => {
  const c = fixture.cases[0];
  let active = 0;
  let peak = 0;
  const order = [];
  let ticket = 0;
  const session = {
    run: async () => {
      const mine = ++ticket;
      active += 1;
      peak = Math.max(peak, active);
      order.push(`start:${mine}`);
      await new Promise((resolve) => setTimeout(resolve, 10));
      active -= 1;
      order.push(`end:${mine}`);
      return { logits: new Tensor("float32", Float32Array.from(c.logits), [c.logits.length]) };
    },
    release: async () => {},
  };
  const { decider } = await deciderFor(c, { session });
  const [first, second] = await Promise.all([
    decider.decide(c.state, c.questionDefs),
    decider.decide(c.state, c.questionDefs),
  ]);
  assert.equal(peak, 1, "one session run at a time");
  assert.deepEqual(order, ["start:1", "end:1", "start:2", "end:2"]);
  assertAnswer(first.answers[0], c.answers[0], "first");
  assertAnswer(second.answers[0], c.answers[0], "second");
  await decider.dispose();
});

test("dispose swallows a failing release", async () => {
  const c = fixture.cases[0];
  const session = {
    run: async () => ({
      logits: new Tensor("float32", Float32Array.from(c.logits), [c.logits.length]),
    }),
    release: async () => { throw new Error("already gone"); },
  };
  const { decider } = await deciderFor(c, { session });
  await assert.doesNotReject(() => decider.dispose());
});

test("prompt decoding falls back to joined ids", async () => {
  const c = fixture.cases[0];
  const tok = tokenizer();
  tok.decode = () => { throw new Error("no decoder"); };
  const { decider } = await deciderFor(c, { tok });
  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(result.prompts[0], c.ids.join(" "));
  await decider.dispose();
});

test("an unresolved special token fails loudly at open time", async () => {
  const tok = tokenizer();
  tok.convert_tokens_to_ids = () => undefined;
  await assert.rejects(
    () => createDecisionTuneDecider({
      ort: { Tensor },
      transformers: { AutoTokenizer: { from_pretrained: async () => tok } },
      device: "wasm",
      sessionFactory: async () => logitsSession(fixture.cases[0]),
    }),
    /tokenizer did not resolve \[CLS\]/,
  );
});
