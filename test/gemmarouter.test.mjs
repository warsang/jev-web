import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import {
  GEMMA_ROUTER_CONFIG_FILE,
  GEMMA_ROUTER_DEFAULTS,
  GEMMA_ROUTER_DEFAULT_MODEL,
  GEMMA_ROUTER_DEFAULT_REVISION,
  GEMMA_ROUTER_ENCODER_FILE,
  GEMMA_ROUTER_FP32_ENCODER_FILE,
  GEMMA_ROUTER_FP32_HEAD_FILE,
  GEMMA_ROUTER_HEAD_FILE,
  GEMMA_ROUTER_MAX_OPTIONS,
  GEMMA_ROUTER_NULL_REGEX,
  GEMMA_ROUTER_NULL_THRESHOLD,
  GEMMA_ROUTER_OPTION_WEIGHT,
  GEMMA_ROUTER_TEMPERATURE,
  buildGemmaRouterTexts,
  createGemmaRouterDecider,
  gemmaRouterAnswers,
  gemmaRouterApplyNullGate,
  gemmaRouterCriteriaText,
  gemmaRouterSims,
  renderGemmaRouterOption,
  renderGemmaRouterQuery,
} from "../src/gemmarouter.mjs";
import { normalizeQuestions } from "../src/questions.mjs";
import { setOptionalFailureHook } from "../src/util.mjs";

const fixture = JSON.parse(readFileSync(
  fileURLToPath(new URL("./fixtures/gemmarouter-protocol.json", import.meta.url)), "utf8"));

const byText = new Map(fixture.texts.map((entry) => [entry.text, entry]));
const byIds = new Map(fixture.texts.map((entry) => [entry.ids.join(","), entry]));

class Tensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

function makeTokenizer() {
  const tokenizer = (text) => {
    const entry = byText.get(text);
    if (!entry) throw new Error(`unexpected tokenize input: ${JSON.stringify(text.slice(0, 80))}`);
    return {
      input_ids: {
        data: BigInt64Array.from(entry.ids, BigInt),
        dims: [1, entry.ids.length],
      },
    };
  };
  tokenizer.pad_token_id = fixture.tokenizer.padTokenId;
  return tokenizer;
}

function charTokenizer() {
  const tokenizer = (text) => {
    const ids = [...String(text)].map((c) => (c.charCodeAt(0) % 90) + 10);
    return {
      input_ids: {
        data: BigInt64Array.from(ids, BigInt),
        dims: [1, ids.length],
      },
    };
  };
  tokenizer.pad_token_id = 0;
  return tokenizer;
}

function makeEncoderSession({ calls = [], delay = 0, stats = null } = {}) {
  return {
    run: async (feeds) => {
      calls.push(feeds);
      if (stats) {
        stats.active += 1;
        stats.maxActive = Math.max(stats.maxActive, stats.active);
      }
      if (delay) await new Promise((resolve) => setTimeout(resolve, delay));
      try {
        const batch = feeds.input_ids.dims[0];
        const width = feeds.input_ids.dims[1];
        const data = new Float32Array(batch * 768);
        for (let row = 0; row < batch; row++) {
          const ids = [];
          for (let t = 0; t < width; t++) {
            if (Number(feeds.attention_mask.data[row * width + t]) === 1) {
              ids.push(String(Number(feeds.input_ids.data[row * width + t])));
            }
          }
          const entry = byIds.get(ids.join(","));
          if (!entry?.embedding) {
            throw new Error(`no fixture embedding for row ${row}`);
          }
          data.set(entry.embedding, row * 768);
        }
        return { embeddings: new Tensor("float32", data, [batch, 768]) };
      } finally {
        if (stats) stats.active -= 1;
      }
    },
    release: async () => {},
  };
}

function makeHeadSession(heads, { calls = [], fail = null } = {}) {
  let index = 0;
  return {
    run: async (feeds) => {
      calls.push(feeds);
      if (fail) throw fail;
      const head = heads[index++];
      if (!head) throw new Error("unexpected head call");
      const K = head.choiceLogits.length;
      return {
        choice_logits: new Tensor("float32", Float32Array.from(head.choiceLogits), [1, K]),
        null_logits: new Tensor("float32", Float32Array.from(head.nullLogits), [1]),
        probabilities: new Tensor("float32", Float32Array.from(head.probabilities), [1, K]),
        null_probability: new Tensor("float32", Float32Array.of(head.nullProbability), [1]),
      };
    },
    release: async () => {},
  };
}

function configFetch(config = fixture.config) {
  return async () => ({ ok: true, json: async () => config });
}

function missingConfigFetch() {
  return async () => ({ ok: false, status: 404 });
}

async function deciderForCase(caseDef, { overrides = {} } = {}) {
  const encoderCalls = [];
  const headCalls = [];
  const heads = caseDef.questions.map((q) => q.head).filter(Boolean);
  const decider = await createGemmaRouterDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => makeTokenizer() } },
    device: "wasm",
    fetchImpl: configFetch(),
    sessionFactory: async (url) => (String(url).includes("encoder")
      ? makeEncoderSession({ calls: encoderCalls })
      : makeHeadSession(heads, { calls: headCalls })),
    ...overrides,
  });
  return { decider, encoderCalls, headCalls };
}

function expectClose(actual, expected, label, tolerance = 1e-4) {
  assert.ok(Number.isFinite(actual), `${label}: not finite (${actual})`);
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `${label}: expected ${expected}, got ${actual}`);
}

function expectCloseArray(actual, expected, label, tolerance = 1e-4) {
  assert.equal(actual.length, expected.length, `${label}: length`);
  expected.forEach((value, i) => expectClose(Number(actual[i]), value, `${label}[${i}]`, tolerance));
}

function expectAnswer(actual, expected, label) {
  assert.equal(actual.type, expected.type, `${label}: type`);
  assert.deepEqual(
    Object.keys(actual.probabilities), Object.keys(expected.probabilities), `${label}: probability keys`);
  for (const [key, value] of Object.entries(expected.probabilities)) {
    expectClose(actual.probabilities[key], value, `${label}: p(${key})`);
  }
  expectClose(actual.confidence, expected.confidence, `${label}: confidence`);
  if (expected.type === "choice") {
    assert.equal(actual.choice, expected.choice, `${label}: choice`);
    assert.equal(actual.index, expected.index, `${label}: index`);
    expectClose(actual.nullProbability, expected.nullProbability, `${label}: nullProbability`);
  } else if (expected.type === "noul") {
    expectClose(actual.noul, expected.noul, `${label}: noul`);
  } else {
    expectClose(actual.score, expected.score, `${label}: score`);
    assert.equal(actual.level, expected.level, `${label}: level`);
  }
}


test("fixture pins the shipped model, revision, files and router config", () => {
  assert.equal(fixture.model, GEMMA_ROUTER_DEFAULT_MODEL);
  assert.equal(fixture.revision, GEMMA_ROUTER_DEFAULT_REVISION);
  assert.equal(fixture.config.embed_dim, GEMMA_ROUTER_DEFAULTS.embedDim);
  assert.equal(fixture.config.max_seq_length, GEMMA_ROUTER_DEFAULTS.maxLen);
  assert.equal(fixture.config.null_threshold, GEMMA_ROUTER_NULL_THRESHOLD);
  assert.equal(GEMMA_ROUTER_TEMPERATURE, 0.05);
  assert.equal(GEMMA_ROUTER_OPTION_WEIGHT, 0.15);
  assert.equal(GEMMA_ROUTER_MAX_OPTIONS, 16);
  assert.equal(GEMMA_ROUTER_ENCODER_FILE, "onnx/encoder_int8.onnx");
  assert.equal(GEMMA_ROUTER_HEAD_FILE, "onnx/decision_head_int8.onnx");
  assert.equal(GEMMA_ROUTER_FP32_ENCODER_FILE, "onnx/encoder.onnx");
  assert.equal(GEMMA_ROUTER_FP32_HEAD_FILE, "onnx/decision_head.onnx");
  assert.equal(GEMMA_ROUTER_CONFIG_FILE, "onnx/router_onnx_config.json");
  assert.equal(fixture.cases.length, 7);
});

test("renderGemmaRouterQuery mirrors the reference fixed query template", () => {
  for (const c of fixture.cases) {
    const questions = normalizeQuestions(c.questionDefs);
    assert.equal(questions.length, c.questions.length, `${c.name}: question count`);
    c.questions.forEach((q, i) => {
      assert.equal(
        renderGemmaRouterQuery(c.state, questions[i]), q.queryText, `${c.name}[${i}]: query`);
    });
  }
  assert.equal(
    renderGemmaRouterQuery("", { instructions: "x" }),
    "task: classification | query: State: (empty)\nQuestion: x");
  assert.equal(
    renderGemmaRouterQuery(null, { instructions: "x" }),
    "task: classification | query: State: (empty)\nQuestion: x");
  assert.equal(
    renderGemmaRouterQuery({}, { instructions: "x" }),
    "task: classification | query: State: (empty)\nQuestion: x");
  assert.equal(
    renderGemmaRouterQuery([], { instructions: "x" }),
    "task: classification | query: State: (empty)\nQuestion: x");
  assert.equal(
    renderGemmaRouterQuery(42, { instructions: "x" }),
    "task: classification | query: State: 42\nQuestion: x");
  assert.equal(
    renderGemmaRouterQuery(true, { instructions: "x" }),
    "task: classification | query: State: true\nQuestion: x");
  assert.equal(
    renderGemmaRouterQuery("plain", { instructions: "x" }),
    "task: classification | query: State: plain\nQuestion: x");
  assert.equal(
    renderGemmaRouterQuery([1, 2], { instructions: "x" }),
    "task: classification | query: State: [1,2]\nQuestion: x");
});

test("renderGemmaRouterOption and gemmaRouterCriteriaText match the reference", () => {
  assert.equal(
    renderGemmaRouterOption("billing", "Payments, refunds and charges"),
    "title: none | text: billing: Payments, refunds and charges");
  assert.equal(
    renderGemmaRouterOption("exchange rate", null),
    "title: none | text: exchange rate");
  assert.equal(
    renderGemmaRouterOption("exchange rate", ""),
    "title: none | text: exchange rate");
  assert.equal(
    renderGemmaRouterOption("x", { b: 1, a: "ünïcode" }),
    'title: none | text: x: {"b":1,"a":"ünïcode"}');
  assert.equal(gemmaRouterCriteriaText({ b: 1, a: "x" }), '{"b":1,"a":"x"}');
  assert.equal(gemmaRouterCriteriaText(null), "{}");
  assert.equal(gemmaRouterCriteriaText(undefined), "{}");
  assert.equal(gemmaRouterCriteriaText("raw"), "raw");
});

test("buildGemmaRouterTexts reproduces every fixture question", () => {
  for (const c of fixture.cases) {
    const built = buildGemmaRouterTexts(c.state, normalizeQuestions(c.questionDefs));
    assert.equal(built.length, c.questions.length, `${c.name}: question count`);
    built.forEach((item, i) => {
      const ref = c.questions[i];
      assert.equal(item.queryText, ref.queryText, `${c.name}[${i}]: query`);
      assert.deepEqual(item.optionTexts, ref.optionTexts, `${c.name}[${i}]: options`);
      if (ref.keys) assert.deepEqual(item.keys, ref.keys, `${c.name}[${i}]: keys`);
      if (ref.descriptions) {
        assert.deepEqual(item.descriptions, ref.descriptions, `${c.name}[${i}]: descriptions`);
      }
    });
  }
  const noulCase = fixture.cases.find((c) => c.name === "noul");
  const built = buildGemmaRouterTexts(noulCase.state, normalizeQuestions(noulCase.questionDefs));
  assert.deepEqual(built[0].keys, ["false", "true"]);
  assert.match(built[0].optionTexts[0], /^title: none \| text: False \/ No: does not match \(/);
  assert.match(built[0].optionTexts[1], /^title: none \| text: True \/ Yes: matches \(/);
  assert.throws(
    () => buildGemmaRouterTexts("state", [{ type: "unknown", instructions: "x" }]),
    /unsupported question type unknown/);
  const withoutCriteria = buildGemmaRouterTexts("state", [{
    type: "choice", instructions: "x", options: ["a", "b"],
  }]);
  assert.deepEqual(withoutCriteria[0].optionTexts, [
    "title: none | text: a",
    "title: none | text: b",
  ]);
});

test("gemmaRouterSims and the null gate reproduce the fixture math", () => {
  for (const c of fixture.cases) {
    if (c.overLong) continue;
    for (const q of c.questions) {
      const queryEmbedding = byText.get(q.queryText).embedding;
      const optionEmbeddings = q.optionTexts.map((text) => byText.get(text).embedding);
      const sims = gemmaRouterSims(queryEmbedding, optionEmbeddings);
      expectCloseArray(sims, q.sims, `${c.name}: sims`, 1e-9);

      const logits = sims.map((sim, i) => sim / GEMMA_ROUTER_TEMPERATURE
        + (q.head ? GEMMA_ROUTER_OPTION_WEIGHT * q.head.choiceLogits[i] : 0));
      expectCloseArray(logits, q.logits, `${c.name}: logits`, 1e-9);

      const source = [...logits];
      const gated = gemmaRouterApplyNullGate({
        keys: q.keys, descriptions: q.descriptions, sims, logits,
      });
      expectCloseArray(gated, q.gatedLogits, `${c.name}: gated logits`, 1e-9);
      assert.deepEqual(logits, source, `${c.name}: gate does not mutate its input`);
    }
  }
});

test("the explicit abstain option gets the calibrated null boost", () => {
  const c = fixture.cases.find((entry) => entry.name === "abstain");
  const q = c.questions[0];
  const nullIndex = q.keys.indexOf("none of the above");
  const inScope = q.sims.filter((_, i) => i !== nullIndex);
  const sMax = Math.max(...inScope);
  const sSecond = [...inScope].sort((a, b) => b - a)[1];
  const gateScore = sMax + 0.35 * (sMax - sSecond);
  const expected = sMax / GEMMA_ROUTER_TEMPERATURE
    + (GEMMA_ROUTER_NULL_THRESHOLD - gateScore) / GEMMA_ROUTER_TEMPERATURE;
  expectClose(q.gatedLogits[nullIndex], expected, "gated null logit", 1e-9);
  q.sims.forEach((_, i) => {
    if (i !== nullIndex) expectClose(q.gatedLogits[i], q.logits[i], `in-scope ${i}`, 1e-12);
  });
  assert.ok(GEMMA_ROUTER_NULL_REGEX.test("none of the above"));
  assert.ok(GEMMA_ROUTER_NULL_REGEX.test("OOS"));
  assert.ok(GEMMA_ROUTER_NULL_REGEX.test("cannot_answer"));
  assert.ok(!GEMMA_ROUTER_NULL_REGEX.test("billing"));
});

test("the null gate stays off for two options and for no null option", () => {
  const two = fixture.cases.find((entry) => entry.name === "empty-state").questions[0];
  assert.deepEqual(
    gemmaRouterApplyNullGate({
      keys: two.keys, descriptions: two.descriptions, sims: two.sims, logits: two.logits,
    }),
    two.logits);
  const plain = fixture.cases.find((entry) => entry.name === "choice-3").questions[0];
  const gated = gemmaRouterApplyNullGate({
    keys: plain.keys, descriptions: plain.descriptions, sims: plain.sims, logits: plain.logits,
  });
  assert.deepEqual(gated, plain.logits);
  const allNull = gemmaRouterApplyNullGate({
    keys: ["none of the above", "unknown", "abstain"],
    descriptions: [],
    sims: [0.1, 0.2, 0.3],
    logits: [1, 2, 3],
  });
  assert.deepEqual(allNull, [1, 2, 3]);
  const singleInScope = gemmaRouterApplyNullGate({
    keys: ["none of the above", "billing", "oos"],
    descriptions: [],
    sims: [0.1, 0.4, 0.2],
    logits: [1, 2, 3],
  });
  expectClose(singleInScope[0], 0.4 / 0.05 + (0.58 - 0.4) / 0.05, "single in-scope null");
  expectClose(singleInScope[2], singleInScope[0], "second null option");
  assert.equal(singleInScope[1], 2);
});

test("gemmaRouterAnswers decodes choice, noul and score answers", () => {
  for (const c of fixture.cases) {
    if (c.overLong) continue;
    const questions = normalizeQuestions(c.questionDefs);
    const answers = gemmaRouterAnswers({
      questions,
      keys: c.questions.map((q) => q.keys),
      probabilities: c.questions.map((q) => q.probabilities),
      nullProbabilities: c.questions.map((q) => q.answer.nullProbability),
    });
    answers.forEach((answer, i) => expectAnswer(answer, c.questions[i].answer, `${c.name}[${i}]`));
  }
});

for (const c of fixture.cases.filter((entry) => !entry.overLong)) {
  test(`createGemmaRouterDecider replays ${c.name}`, async () => {
    const { decider, encoderCalls, headCalls } = await deciderForCase(c);
    assert.equal(decider.info.family, "gemma-router");
    assert.equal(decider.info.model, fixture.model);
    assert.equal(decider.info.revision, fixture.revision);
    assert.equal(decider.info.device, "wasm");
    assert.equal(decider.info.maxLen, fixture.config.max_seq_length);
    assert.equal(decider.info.temperature, GEMMA_ROUTER_TEMPERATURE);
    assert.equal(decider.info.nullThreshold, GEMMA_ROUTER_NULL_THRESHOLD);
    assert.match(decider.info.configSource, /router_onnx_config\.json$/);

    const result = await decider.decide(c.state, c.questionDefs);
    assert.equal(result.truncated, false);
    assert.deepEqual(result.prompts, c.questions.map((q) => q.queryText));
    let expectedLength = 0;
    c.questions.forEach((q) => {
      expectedLength += byText.get(q.queryText).ids.length;
      q.optionTexts.forEach((text) => { expectedLength += byText.get(text).ids.length; });
    });
    assert.equal(result.length, expectedLength);
    assert.ok(result.timings.totalMs >= 0);
    assert.ok(result.timings.encoderMs >= 0);
    assert.ok(result.timings.headMs >= 0);

    assert.equal(encoderCalls.length, 1, "one encoder pass for the whole record");
    assert.equal(Number(encoderCalls[0].input_ids.dims[0]), c.questions.reduce(
      (sum, q) => sum + 1 + q.optionTexts.length, 0) - duplicatedOptionCount(c));
    assert.deepEqual(encoderCalls[0].input_ids.dims, [encoderCalls[0].input_ids.dims[0], encoderCalls[0].input_ids.dims[1]]);

    headCalls.forEach((call, i) => {
      const q = c.questions[i];
      assert.deepEqual(call.query_emb.dims, [1, 768]);
      assert.deepEqual(call.option_embs.dims, [1, q.optionTexts.length, 768]);
      expectCloseArray(
        Array.from(call.query_emb.data), byText.get(q.queryText).embedding,
        `${c.name}[${i}]: query embedding`, 1e-9);
      q.optionTexts.forEach((text, k) => {
        expectCloseArray(
          Array.from(call.option_embs.data.subarray(k * 768, (k + 1) * 768)),
          byText.get(text).embedding,
          `${c.name}[${i}]: option ${k} embedding`, 1e-9);
      });
    });

    result.answers.forEach((answer, i) => {
      expectAnswer(answer, c.questions[i].answer, `${c.name}[${i}]`);
    });
    await decider.dispose();
  });
}

function duplicatedOptionCount(c) {
  const seen = new Set();
  let duplicates = 0;
  for (const q of c.questions) {
    for (const text of [q.queryText, ...q.optionTexts]) {
      if (seen.has(text)) duplicates += 1;
      else seen.add(text);
    }
  }
  return duplicates;
}

test("an over-long rendered query raises RangeError instead of truncating", async () => {
  const c = fixture.cases.find((entry) => entry.name === "over-long");
  assert.equal(c.overLong, true);
  assert.ok(c.questions[0].tokens > fixture.config.max_seq_length);
  const encoderCalls = [];
  const decider = await createGemmaRouterDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => makeTokenizer() } },
    device: "wasm",
    fetchImpl: configFetch(),
    sessionFactory: async (url) => (String(url).includes("encoder")
      ? makeEncoderSession({ calls: encoderCalls })
      : makeHeadSession([])),
  });
  await assert.rejects(
    () => decider.decide(c.state, c.questionDefs),
    /exceeds the 2048-token context limit \(no truncation\)/);
  assert.equal(encoderCalls.length, 0, "the encoder never runs on an over-long input");
  await decider.dispose();
});

test("encoder and head output shapes are validated", async () => {
  const c = fixture.cases.find((entry) => entry.name === "choice-3");
  const badEncoder = {
    run: async (feeds) => {
      const batch = feeds.input_ids.dims[0];
      return { embeddings: new Tensor("float32", new Float32Array(batch * 7), [batch, 7]) };
    },
    release: async () => {},
  };
  const badShapes = await createGemmaRouterDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => makeTokenizer() } },
    device: "wasm",
    fetchImpl: configFetch(),
    sessionFactory: async (url) => (String(url).includes("encoder") ? badEncoder : makeHeadSession([])),
  });
  await assert.rejects(
    () => badShapes.decide(c.state, c.questionDefs),
    /invalid encoder embeddings shape/);
  await badShapes.dispose();

  const badHead = {
    run: async (feeds) => {
      const K = feeds.option_embs.dims[1];
      return {
        choice_logits: new Tensor("float32", new Float32Array(K + 1), [1, K + 1]),
        null_probability: new Tensor("float32", Float32Array.of(0), [1]),
      };
    },
    release: async () => {},
  };
  const badHeadDecider = await createGemmaRouterDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => makeTokenizer() } },
    device: "wasm",
    fetchImpl: configFetch(),
    sessionFactory: async (url) => (String(url).includes("encoder")
      ? makeEncoderSession()
      : badHead),
  });
  await assert.rejects(
    () => badHeadDecider.decide(c.state, c.questionDefs),
    /invalid head choice_logits shape/);
  await badHeadDecider.dispose();

  const noNullHead = {
    run: async (feeds) => {
      const K = feeds.option_embs.dims[1];
      return { choice_logits: new Tensor("float32", new Float32Array(K), [1, K]) };
    },
    release: async () => {},
  };
  const noNullDecider = await createGemmaRouterDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => makeTokenizer() } },
    device: "wasm",
    fetchImpl: configFetch(),
    sessionFactory: async (url) => (String(url).includes("encoder")
      ? makeEncoderSession()
      : noNullHead),
  });
  await assert.rejects(
    () => noNullDecider.decide(c.state, c.questionDefs),
    /head did not return null_probability/);
  await noNullDecider.dispose();
});

test("more than GEMMA_ROUTER_MAX_OPTIONS options skip the head", async () => {
  const options = Array.from({ length: 17 }, (_, i) => `option ${i + 1}`);
  const questions = [{
    type: "choice",
    instructions: "Pick one.",
    options,
    criteria: Object.fromEntries(options.map((option) => [option, `Description ${option}`])),
  }];
  const headCalls = [];
  const encoder = {
    run: async (feeds) => {
      const batch = feeds.input_ids.dims[0];
      const data = new Float32Array(batch * 768).fill(0.01);
      return { embeddings: new Tensor("float32", data, [batch, 768]) };
    },
    release: async () => {},
  };
  const head = {
    run: async (feeds) => {
      headCalls.push(feeds);
      throw new Error("head must not run above the option cap");
    },
    release: async () => {},
  };
  const decider = await createGemmaRouterDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    device: "wasm",
    fetchImpl: configFetch(),
    sessionFactory: async (url) => (String(url).includes("encoder") ? encoder : head),
  });
  const result = await decider.decide("state", questions);
  assert.equal(headCalls.length, 0);
  assert.equal(result.answers[0].type, "choice");
  assert.equal(Object.keys(result.answers[0].probabilities).length, 17);
  assert.equal(result.answers[0].nullProbability, null);
  expectClose(result.answers[0].confidence, 1 / 17, "uniform confidence");
  await decider.dispose();
});

test("webgpu failures retry both graphs on wasm and report the fallback", async () => {
  const c = fixture.cases.find((entry) => entry.name === "choice-3");
  const phases = [];
  let webgpuAttempts = 0;
  const decider = await createGemmaRouterDecider({
    ort: { Tensor, env: { wasm: {} } },
    transformers: { AutoTokenizer: { from_pretrained: async () => makeTokenizer() } },
    device: "webgpu",
    fetchImpl: configFetch(),
    onProgress: (event) => phases.push(event.phase),
    sessionFactory: async (url, options) => {
      if (options.executionProviders.includes("webgpu")) {
        webgpuAttempts += 1;
        throw new Error("WebGPU is not available");
      }
      return String(url).includes("encoder")
        ? makeEncoderSession()
        : makeHeadSession([c.questions[0].head]);
    },
  });
  assert.equal(webgpuAttempts, 1);
  assert.equal(decider.info.device, "wasm");
  assert.ok(phases.some((phase) => /webgpu unavailable/.test(phase)));
  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(result.answers[0].choice, c.questions[0].answer.choice);
  await decider.dispose();
});

test("missing router config falls back to the pinned defaults", async () => {
  const { decider } = await deciderForCase(fixture.cases[0], {
    overrides: { fetchImpl: missingConfigFetch() },
  });
  assert.equal(decider.info.configSource, null);
  assert.equal(decider.info.maxLen, 2048);
  assert.equal(decider.info.temperature, 0.05);
  assert.equal(decider.info.nullThreshold, 0.58);
  await decider.dispose();

  const failed = await deciderForCase(fixture.cases[0], {
    overrides: { fetchImpl: async () => { throw new Error("config transport failed"); } },
  });
  assert.equal(failed.decider.info.configSource, null);
  assert.equal(failed.decider.info.maxLen, 2048);
  await failed.decider.dispose();
});

test("a custom router config and explicit maxLen override the defaults", async () => {
  const { decider } = await deciderForCase(fixture.cases[0], {
    overrides: {
      fetchImpl: configFetch({
        ...fixture.config,
        max_seq_length: 512,
        null_threshold: 0.7,
        decision_temperature: 0.1,
      }),
      maxLen: 256,
    },
  });
  assert.equal(decider.info.maxLen, 256);
  assert.equal(decider.info.temperature, 0.1);
  assert.equal(decider.info.nullThreshold, 0.7);
  assert.match(decider.info.configSource, /router_onnx_config\.json$/);
  await decider.dispose();
});

test("the default session factory downloads both graphs and merges wasmPaths", async () => {
  const c = fixture.cases.find((entry) => entry.name === "choice-3");
  const fetched = [];
  const created = [];
  const ort = {
    Tensor,
    env: { wasm: {} },
    InferenceSession: {
      create: async (bytes) => {
        const kind = created.length === 0 ? "encoder" : "head";
        created.push({ kind, bytes });
        return kind === "encoder"
          ? makeEncoderSession()
          : makeHeadSession([c.questions[0].head]);
      },
    },
  };
  const fetchImpl = async (url, init) => {
    fetched.push(`${init?.method ?? "GET"} ${url}`);
    if (String(url).includes("router_onnx_config.json")) {
      return { ok: true, json: async () => fixture.config };
    }
    if (init?.method === "HEAD") return { ok: false, status: 404 };
    return {
      ok: true,
      arrayBuffer: async () => Uint8Array.from([1, 2, 3]).buffer,
    };
  };
  const decider = await createGemmaRouterDecider({
    ort,
    transformers: { AutoTokenizer: { from_pretrained: async () => makeTokenizer() } },
    device: "wasm",
    fetchImpl,
    wasmPaths: "https://cdn.test/ort/",
  });
  assert.equal(ort.env.wasm.wasmPaths, "https://cdn.test/ort/");
  assert.equal(created.length, 2);
  assert.equal(created[0].kind, "encoder");
  assert.equal(created[1].kind, "head");
  assert.ok(fetched.some((line) => line.endsWith(GEMMA_ROUTER_ENCODER_FILE)));
  assert.ok(fetched.some((line) => line.endsWith(GEMMA_ROUTER_HEAD_FILE)));
  const result = await decider.decide(c.state, c.questionDefs);
  assert.equal(result.answers[0].type, "choice");
  await decider.dispose();
});

test("strings shared by questions are encoded once and batchSize is respected", async () => {
  const shared = ["alpha", "beta", "gamma"];
  const questions = [
    { type: "choice", instructions: "First?", options: shared, criteria: {} },
    { type: "choice", instructions: "Second?", options: shared, criteria: {} },
  ];
  const calls = [];
  const encoder = {
    run: async (feeds) => {
      calls.push(feeds);
      const batch = feeds.input_ids.dims[0];
      const data = new Float32Array(batch * 768).fill(0.01);
      return { embeddings: new Tensor("float32", data, [batch, 768]) };
    },
    release: async () => {},
  };
  const headCalls = [];
  const head = {
    run: async (feeds) => {
      headCalls.push(feeds);
      const K = feeds.option_embs.dims[1];
      return {
        choice_logits: new Tensor("float32", new Float32Array(K), [1, K]),
        null_probability: new Tensor("float32", Float32Array.of(0.5), [1]),
      };
    },
    release: async () => {},
  };
  const decider = await createGemmaRouterDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    device: "wasm",
    fetchImpl: configFetch(),
    batchSize: 2,
    sessionFactory: async (url) => (String(url).includes("encoder") ? encoder : head),
  });
  const result = await decider.decide("state", questions);
  assert.equal(result.answers.length, 2);
  assert.equal(headCalls.length, 2);
  assert.deepEqual(calls.map((call) => call.input_ids.dims[0]), [2, 2, 1]);
  assert.equal(calls.reduce((total, call) => total + call.input_ids.dims[0], 0), 5);
  await decider.dispose();
});

test("dispose swallows release failures and reports them", async () => {
  const c = fixture.cases.find((entry) => entry.name === "choice-3");
  const failures = [];
  const restore = setOptionalFailureHook({
    enabled: true,
    listener: (error) => failures.push(error),
  });
  try {
    const failing = {
      run: async () => { throw new Error("unused"); },
      release: async () => { throw new Error("release failed"); },
    };
    const decider = await createGemmaRouterDecider({
      ort: { Tensor },
      transformers: { AutoTokenizer: { from_pretrained: async () => makeTokenizer() } },
      device: "wasm",
      fetchImpl: configFetch(),
      sessionFactory: async () => failing,
    });
    await decider.dispose();
    assert.equal(failures.length, 2);
    assert.match(failures[0].message, /release failed/);
    assert.equal(typeof c.name, "string");
  } finally {
    restore();
  }
});

test("decide calls are serialized on one queue", async () => {
  const c = fixture.cases.find((entry) => entry.name === "choice-3");
  const stats = { active: 0, maxActive: 0 };
  const encoderCalls = [];
  const encoder = makeEncoderSession({ calls: encoderCalls, delay: 5, stats });
  const head = makeHeadSession([c.questions[0].head, c.questions[0].head]);
  const decider = await createGemmaRouterDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => makeTokenizer() } },
    device: "wasm",
    fetchImpl: configFetch(),
    sessionFactory: async (url) => (String(url).includes("encoder") ? encoder : head),
  });
  const [first, second] = await Promise.all([
    decider.decide(c.state, c.questionDefs),
    decider.decide(c.state, c.questionDefs),
  ]);
  assert.equal(stats.maxActive, 1);
  assert.equal(encoderCalls.length, 2);
  assert.equal(first.answers[0].choice, second.answers[0].choice);
  await decider.dispose();
});

test("family defaults and the fp32 alternates are stable", () => {
  assert.equal(GEMMA_ROUTER_DEFAULTS.embedDim, 768);
  assert.equal(GEMMA_ROUTER_DEFAULTS.maxLen, 2048);
  assert.equal(GEMMA_ROUTER_DEFAULTS.marginThreshold, 0.4);
  assert.equal(GEMMA_ROUTER_DEFAULTS.queryPrompt, "task: classification | query: ");
  assert.equal(GEMMA_ROUTER_DEFAULTS.optionPrompt, "title: none | text: ");
});
