import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

import {
  STARTLUX_DEFAULTS,
  STARTLUX_DEFAULT_FILE,
  STARTLUX_DEFAULT_MODEL,
  STARTLUX_DEFAULT_REVISION,
  STARTLUX_DECISION_CONFIG_FILE,
  STARTLUX_FP16_FILE,
  STARTLUX_LETTER_TOKEN_IDS,
  STARTLUX_MAX_OPTIONS,
  STARTLUX_Q4F16_FILE,
  STARTLUX_TEMPERATURES,
  STARTLUX_WIDE_CHOICE,
  buildStartLuxPrompt,
  createStartLuxDecider,
  renderStartLuxChat,
  startLuxAnswers,
  startLuxLetterIndex,
  startLuxProbabilities,
  startLuxQuestionDef,
  startLuxWideChoice,
} from "../src/startlux.mjs";
import {
  annotateStartLuxIndices,
  renderStartLuxJson,
  renderStartLuxState,
  startLuxCombineWide,
  startLuxOptionLines,
  startLuxValueText,
  startLuxWideGroups,
} from "../src/startlux/protocol.mjs";
import {
  STARTLUX_ANNOTATE_MIN,
  STARTLUX_DEFAULT_MAX_LEN,
  STARTLUX_LETTERS,
  STARTLUX_MAX_LEVELS,
  STARTLUX_SYSTEM,
  STARTLUX_THINK_OFF_SUFFIX,
} from "../src/startlux/constants.mjs";
import { normalizeQuestions } from "../src/questions.mjs";

const fixture = JSON.parse(readFileSync(
  fileURLToPath(new URL("./fixtures/startlux-protocol.json", import.meta.url)), "utf8"));

class Tensor {
  constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
}

function jsonResponse(value, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    text: async () => JSON.stringify(value),
    headers: { get: () => null },
  };
}

function bytesResponse(bytes) {
  return {
    ok: true,
    status: 200,
    arrayBuffer: async () => Uint8Array.from(bytes).buffer,
    headers: { get: () => String(bytes.length) },
  };
}

function fixtureFetch() {
  return async (url, init) => {
    if (init?.method === "HEAD") return { ok: false, status: 404 };
    if (String(url).endsWith(STARTLUX_DECISION_CONFIG_FILE)) return jsonResponse(fixture.decisionConfig);
    if (String(url).endsWith("config.json")) return jsonResponse(fixture.modelConfig);
    return { ok: false, status: 404 };
  };
}

function fixtureTokenizer({ decodeThrows = false } = {}) {
  const forward = new Map(fixture.pieces);
  const reverse = new Map(fixture.pieces.map(([text, ids]) => [ids.join(","), text]));
  const tok = (text) => {
    const ids = forward.get(text);
    if (!ids) throw new Error(`unexpected tokenizer input: ${JSON.stringify(text.slice(0, 80))}`);
    return { input_ids: { data: BigInt64Array.from(ids, BigInt) } };
  };
  tok.decode = (ids) => {
    if (decodeThrows) throw new Error("decode unavailable");
    return reverse.get(Array.from(ids).join(",")) ?? Array.from(ids).join(" ");
  };
  return tok;
}

function charTokenizer() {
  const tok = (text) => ({
    input_ids: { data: BigInt64Array.from(Array.from(text), (char) => BigInt(char.codePointAt(0))) },
  });
  tok.decode = (ids) => String.fromCodePoint(...Array.from(ids, Number));
  return tok;
}

function fixtureSession(forwards) {
  let cursor = 0;
  const session = {
    async run(inputs) {
      const expected = forwards[cursor];
      if (!expected) throw new Error("unexpected forward pass");
      assert.deepEqual(Array.from(inputs.input_ids.data, Number), expected.ids);
      assert.deepEqual(inputs.input_ids.dims, [1, expected.ids.length]);
      assert.equal(inputs.input_ids.type, "int64");
      cursor += 1;
      return { letter_logits: new Tensor("float32", Float32Array.from(expected.logits), [1, 26]) };
    },
    release: async () => {},
  };
  return { session, calls: () => cursor };
}

function firstOptionSession() {
  return {
    run: async () => {
      const logits = new Float32Array(26).fill(-1);
      logits[0] = 4;
      return { letter_logits: new Tensor("float32", logits, [1, 26]) };
    },
    release: async () => {},
  };
}

test("startlux constants pin the verified checkpoint", () => {
  assert.equal(STARTLUX_DEFAULT_MODEL, "QCTech/StartLux-Decision-v1.1-0.8B-Instant-ONNX");
  assert.equal(STARTLUX_DEFAULT_REVISION, "af15425c4957e88351f6cb98e12af6b7f6daa28f");
  assert.equal(STARTLUX_DEFAULT_FILE, "onnx/model_q4.onnx");
  assert.equal(STARTLUX_Q4F16_FILE, "onnx/model_q4f16.onnx");
  assert.equal(STARTLUX_FP16_FILE, "onnx/model_fp16.onnx");
  assert.equal(STARTLUX_DECISION_CONFIG_FILE, "decision_config.json");
  assert.equal(STARTLUX_MAX_OPTIONS, 26);
  assert.equal(STARTLUX_DEFAULT_MAX_LEN, 262144);
  assert.equal(STARTLUX_MAX_LEVELS, 10);
  assert.equal(STARTLUX_ANNOTATE_MIN, 8);
  assert.equal(STARTLUX_DEFAULTS.maxLen, null);
  assert.equal(STARTLUX_LETTERS.length, 26);
  assert.deepEqual(STARTLUX_TEMPERATURES, { noul: 1.0411, choice: 1.4364, score: 1.4021 });
  assert.deepEqual(STARTLUX_WIDE_CHOICE, { group: 25, keep: 3, residual: 0.001 });
  assert.equal(STARTLUX_LETTER_TOKEN_IDS.length, 26);
  assert.equal(STARTLUX_LETTER_TOKEN_IDS[0], 32);
  assert.equal(STARTLUX_LETTER_TOKEN_IDS[25], 57);
  assert.match(STARTLUX_SYSTEM, /^Apply the criterion/);
  assert.equal(STARTLUX_THINK_OFF_SUFFIX, "<think>\n\n</think>\n\n");
});

test("fixture sanity: provenance, config and tokenizer letters", () => {
  assert.equal(fixture.model, STARTLUX_DEFAULT_MODEL);
  assert.equal(fixture.revision, STARTLUX_DEFAULT_REVISION);
  assert.deepEqual(fixture.decisionConfig.letter_token_ids, STARTLUX_LETTER_TOKEN_IDS);
  assert.deepEqual(fixture.decisionConfig.temperature_by_type, STARTLUX_TEMPERATURES);
  assert.deepEqual(fixture.decisionConfig.wide_choice, STARTLUX_WIDE_CHOICE);
  assert.equal(fixture.decisionConfig.max_options_per_pass, STARTLUX_MAX_OPTIONS);
  assert.equal(fixture.decisionConfig.prompt_attention, "bidirectional");
  assert.deepEqual(fixture.letters.tokenIds, STARTLUX_LETTER_TOKEN_IDS);
  assert.equal(fixture.modelConfig.max_position_embeddings, STARTLUX_DEFAULT_MAX_LEN);
  assert.ok(fixture.files.graphBytes > 0);
  assert.ok(fixture.files.externalDataBytes > 0);
  for (const entry of fixture.pieces) {
    assert.ok(Array.isArray(entry[0]) === false && entry[1].length > 0);
  }
});

test("renderStartLuxState mirrors the reference state_text", () => {
  assert.equal(renderStartLuxState("as is  "), "as is  ");
  assert.equal(renderStartLuxState(null), "");
  assert.equal(renderStartLuxState(undefined), "");
  assert.equal(renderStartLuxState([]), "");
  assert.equal(renderStartLuxState({}), "");
  assert.equal(renderStartLuxState([1, 2]), "[1, 2]");
  assert.equal(renderStartLuxState({ b: 1, a: "ünïcode ✓" }), '{"b": 1, "a": "ünïcode ✓"}');
  assert.equal(renderStartLuxState(true), "true");
  assert.equal(renderStartLuxState(2.5), "2.5");
  assert.equal(renderStartLuxJson(undefined), "null");
  assert.equal(renderStartLuxJson(0), "0");
  assert.equal(renderStartLuxJson(false), "false");
});

test("annotateStartLuxIndices adds indices to long arrays only", () => {
  assert.deepEqual(annotateStartLuxIndices([1, 2, 3]), [1, 2, 3]);
  const short = annotateStartLuxIndices([{ a: 1 }]);
  assert.deepEqual(short, [{ a: 1 }]);
  const items = Array.from({ length: 8 }, (_, index) => index);
  assert.deepEqual(annotateStartLuxIndices(items), items.map((value, index) => ({ _index: index, value })));
  const objects = Array.from({ length: 8 }, (_, index) => ({ name: `n${index}` }));
  assert.deepEqual(annotateStartLuxIndices(objects)[0], { _index: 0, name: "n0" });
  assert.deepEqual(
    annotateStartLuxIndices({ list: items }, 20),
    { list: items },
    "minLen is honoured",
  );
  assert.deepEqual(annotateStartLuxIndices([[[1]]]), [[[1]]]);
});

test("startLuxValueText trims strings and renders other JSON values", () => {
  assert.equal(startLuxValueText("  x  "), "x");
  assert.equal(startLuxValueText("   "), null);
  assert.equal(startLuxValueText(null), null);
  assert.equal(startLuxValueText(undefined), null);
  assert.equal(startLuxValueText({ a: 1 }), '{"a": 1}');
  assert.equal(startLuxValueText([1, 2]), "[1, 2]");
});

test("startLuxQuestionDef normalizes the three question kinds", () => {
  const choice = startLuxQuestionDef({
    type: "choice",
    instructions: "Pick",
    options: ["b", "a"],
    criteria: { a: "  Alpha ", b: null },
  });
  assert.deepEqual(choice, {
    type: "choice",
    instructions: "Pick",
    options: [{ id: "b", criterion: null }, { id: "a", criterion: "Alpha" }],
  });
  const noul = startLuxQuestionDef({ type: "noul", instructions: "" });
  assert.deepEqual(noul, {
    type: "noul",
    instructions: "Which answer fits the evidence?",
    options: [{ id: "true", criterion: null }, { id: "false", criterion: null }],
  });
  const noulCriteria = startLuxQuestionDef({
    type: "noul", instructions: "q", criteria: { false: "no", true: "yes" },
  });
  assert.deepEqual(noulCriteria.options, [
    { id: "true", criterion: "yes" },
    { id: "false", criterion: "no" },
  ]);
  const score = startLuxQuestionDef({ type: "score", instructions: "How?", options: ["lo", "hi"] });
  assert.deepEqual(score.options, [
    { id: "0", criterion: "lo" },
    { id: "1", criterion: "hi" },
  ]);
  const empty = startLuxQuestionDef({ type: "choice", instructions: "q" });
  assert.deepEqual(empty.options, []);
  assert.throws(() => startLuxQuestionDef({ type: "bool", instructions: "q" }), /unsupported question type/);
});

test("startLuxOptionLines mirrors the reference lettering", () => {
  const hidden = startLuxOptionLines({
    type: "choice",
    options: [
      { id: "A", criterion: "Paris" },
      { id: "B", criterion: "Rome" },
    ],
  });
  assert.deepEqual(hidden, ["A) Paris", "B) Rome"]);
  const visible = startLuxOptionLines({
    type: "choice",
    options: [
      { id: "billing", criterion: "Payments" },
      { id: "other", criterion: null },
    ],
  });
  assert.deepEqual(visible, ["A) billing: Payments", "B) other"]);
  const same = startLuxOptionLines({
    type: "choice",
    options: [
      { id: "refund", criterion: "Refund" },
      { id: "blank", criterion: "   " },
    ],
  });
  assert.deepEqual(same, ["A) refund", "B) blank"]);
  const noul = startLuxOptionLines({
    type: "noul",
    options: [
      { id: "true", criterion: null },
      { id: "false", criterion: "No signal." },
    ],
  });
  assert.deepEqual(noul, ["A) yes", "B) no: No signal."]);
  const bareMixed = startLuxOptionLines({
    type: "choice",
    options: [
      { id: "A", criterion: "Paris" },
      { id: "2", criterion: null },
    ],
  });
  assert.deepEqual(bareMixed, ["A) A: Paris", "B) 2"]);
});

test("renderStartLuxChat writes the thinking-off Qwen chat template", () => {
  const rendered = renderStartLuxChat("  sys  ", "  user text  ");
  assert.equal(
    rendered,
    "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nuser text<|im_end|>\n"
    + "<|im_start|>assistant\n<think>\n\n</think>\n\n");
});

test("buildStartLuxPrompt reproduces every reference prompt in the fixture", () => {
  for (const item of fixture.cases) {
    if (item.error) continue;
    for (const forward of item.forwards) {
      assert.match(forward.prompt, /^<\|im_start\|>system\n/);
      assert.ok(forward.prompt.endsWith("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }
    const questions = normalizeQuestions(item.questions);
    for (const question of questions) {
      const def = startLuxQuestionDef(question);
      if (def.options.length > STARTLUX_MAX_OPTIONS) continue;
      const prompt = buildStartLuxPrompt(item.state, def);
      assert.ok(item.forwards.some((forward) => forward.prompt === prompt));
    }
  }
  assert.equal(
    buildStartLuxPrompt("", startLuxQuestionDef({
      type: "noul", instructions: "q",
    })),
    renderStartLuxChat(
      STARTLUX_SYSTEM,
      "Evidence:\n(none)\n\nQuestion: q\nOptions:\nA) yes\nB) no",
    ),
  );
});

test("buildStartLuxPrompt rejects malformed definitions", () => {
  const base = startLuxQuestionDef({ type: "choice", instructions: "q", options: ["a", "b"] });
  assert.throws(() => buildStartLuxPrompt("s", null), /must be an object/);
  assert.throws(() => buildStartLuxPrompt("s", { ...base, type: "bool" }), /unknown question type/);
  assert.throws(() => buildStartLuxPrompt("s", { ...base, instructions: "  " }), /instructions are required/);
  assert.throws(() => buildStartLuxPrompt("s", { type: "choice", instructions: "q" }), /2 to 26 options/);
  assert.throws(() => buildStartLuxPrompt("s", { ...base, options: "nope" }), /2 to 26 options/);
  assert.throws(() => buildStartLuxPrompt("s", { ...base, options: [base.options[0]] }), /2 to 26 options/);
  const many = Array.from({ length: 27 }, (_, index) => ({ id: `o${index}`, criterion: null }));
  assert.throws(() => buildStartLuxPrompt("s", { ...base, options: many }), /2 to 26 options/);
  assert.throws(
    () => buildStartLuxPrompt("s", { ...base, options: [{ id: "", criterion: null }, base.options[1]] }),
    /bad option id/);
  assert.throws(
    () => buildStartLuxPrompt("s", { ...base, options: [{ id: "a\nb", criterion: null }, base.options[1]] }),
    /bad option id/);
  assert.throws(
    () => buildStartLuxPrompt("s", { ...base, options: [{ id: "x".repeat(201), criterion: null }, base.options[1]] }),
    /bad option id/);
  assert.throws(
    () => buildStartLuxPrompt("s", { ...base, options: [{ id: 5, criterion: null }, base.options[1]] }),
    /bad option id/);
  assert.throws(
    () => buildStartLuxPrompt("s", { ...base, options: [{ id: "a", criterion: 5 }, base.options[1]] }),
    /description must be a string/);
  assert.throws(
    () => buildStartLuxPrompt("s", { ...base, options: [base.options[0], base.options[0]] }),
    /duplicate option id/);
  assert.throws(
    () => buildStartLuxPrompt("s", {
      type: "noul", instructions: "q",
      options: [{ id: "yes", criterion: null }, { id: "no", criterion: null }],
    }),
    /yes\/no options must be 'true' and 'false'/);
  const eleven = Array.from({ length: 11 }, (_, index) => ({ id: String(index), criterion: null }));
  assert.throws(
    () => buildStartLuxPrompt("s", { type: "score", instructions: "q", options: eleven }),
    /2 to 10 levels/);
});

test("startLuxLetterIndex maps A..Z", () => {
  assert.equal(startLuxLetterIndex("A"), 0);
  assert.equal(startLuxLetterIndex("a"), 0);
  assert.equal(startLuxLetterIndex("Z"), 25);
  assert.equal(startLuxLetterIndex("AB"), -1);
  assert.equal(startLuxLetterIndex(""), -1);
});

test("startLuxProbabilities is softmax over the listed letters", () => {
  assert.deepEqual(startLuxProbabilities([0, 0]), [0.5, 0.5]);
  const warm = startLuxProbabilities([2, 0], 2);
  assert.ok(Math.abs(warm[0] - 0.7310585786300049) < 1e-12);
  for (const item of fixture.cases) {
    if (item.error) continue;
    const first = item.forwards[0];
    const question = item.questions[0];
    const temperature = question.type === "noul"
      ? fixture.defaults.temperatures.noul
      : fixture.defaults.temperatures[question.type];
    const probs = startLuxProbabilities(first.logits.slice(0, first.probs.length), temperature);
    probs.forEach((value, index) => {
      assert.ok(Math.abs(value - first.probs[index]) < 1e-9);
    });
  }
});

test("startLuxWideGroups splits near-equal consecutive groups", () => {
  const keys = Array.from({ length: 30 }, (_, index) => `o${index}`);
  assert.deepEqual(startLuxWideGroups(keys, 25).map((group) => group.length), [15, 15]);
  assert.deepEqual(startLuxWideGroups(keys, 8).map((group) => group.length), [8, 8, 7, 7]);
  assert.deepEqual(startLuxWideGroups(keys, 7).map((group) => group.length), [6, 6, 6, 6, 6]);
  assert.deepEqual(startLuxWideGroups(keys, 100), [keys]);
  assert.deepEqual(startLuxWideGroups(["a", "b"], 1).map((group) => group.length), [1, 1]);
  assert.throws(() => startLuxWideGroups([], 25), /needs options/);
  assert.throws(() => startLuxWideGroups(keys, 0), /group size must be positive/);
});

test("startLuxWideChoice keeps the best of every group and caps finalists", () => {
  const keys = Array.from({ length: 30 }, (_, index) => `o${index}`);
  const groupProbs = [keys.slice(0, 15).map((_, index) => index / 100), keys.slice(15).map((_, index) => index / 100)];
  const result = startLuxWideChoice(keys, groupProbs, { group: 25, keep: 3, maxOptions: 26 });
  assert.deepEqual(result.groups.map((group) => group.length), [15, 15]);
  assert.equal(result.finalists.length, 6);
  assert.deepEqual(result.finalists, ["o14", "o13", "o12", "o29", "o28", "o27"]);
  assert.equal(result.first.o0, 0);
  assert.ok(Math.abs(result.first.o29 - 0.14) < 1e-12);

  const fine = startLuxWideChoice(keys, Array.from({ length: 15 }, () => [0.5, 0.5]), { group: 2, keep: 3, maxOptions: 26 });
  assert.equal(fine.finalists.length, 26);
  assert.throws(() => startLuxWideChoice(keys, [groupProbs[0]], { group: 25 }), /needs 2 group read-outs/);
  assert.throws(() => startLuxWideChoice(keys, "nope", { group: 25 }), /needs 2 group read-outs/);
  assert.throws(() => startLuxWideChoice(keys, [keys.slice(0, 15), keys.slice(15).slice(0, 14).map(() => 1)], { group: 25 }), /needs 15 probabilities/);
  assert.throws(() => startLuxWideChoice(keys, [keys.slice(0, 15), "nope"], { group: 25 }), /needs 15 probabilities/);
});

test("startLuxCombineWide spreads the residual over knocked-out options", () => {
  const first = { a: 0.5, b: 0.3, c: 0.2 };
  const combined = startLuxCombineWide(first, ["b", "a"], [0.8, 0.2], 0.001);
  assert.ok(Math.abs(combined.a + combined.b + combined.c - 1) < 1e-12);
  assert.ok(Math.abs(combined.a - 0.2 * 0.999) < 1e-12);
  assert.ok(Math.abs(combined.c - 0.001) < 1e-12);
  const all = startLuxCombineWide({ a: 0.5, b: 0.5 }, ["a", "b"], [0.25, 0.75], 0.5);
  assert.ok(Math.abs(all.a - 0.25) < 1e-12);
  assert.ok(Math.abs(all.b - 0.75) < 1e-12);
});

test("startLuxAnswers decodes choice, noul and score like the reference", () => {
  const questions = normalizeQuestions([
    {
      type: "choice",
      instructions: "q",
      options: ["billing", "engineering", "other"],
      criteria: { billing: "p", engineering: "b", other: null },
    },
    { type: "noul", instructions: "q" },
    { type: "score", instructions: "q", options: ["a", "b", "c", "d", "e"] },
  ]);
  const probs = [[0.2, 0.5, 0.3], [0.7, 0.3], [0.05, 0.1, 0.15, 0.3, 0.4]];
  const answers = startLuxAnswers({ probs, questions });
  assert.equal(answers[0].type, "choice");
  assert.equal(answers[0].choice, "engineering");
  assert.equal(answers[0].index, 1);
  assert.deepEqual(answers[0].probabilities, { billing: 0.2, engineering: 0.5, other: 0.3 });
  assert.ok(Math.abs(answers[0].confidence - 0.25) < 1e-12);
  assert.equal(answers[1].type, "noul");
  assert.ok(Math.abs(answers[1].noul - 0.7) < 1e-12);
  assert.deepEqual(answers[1].probabilities, { no: 0.3, yes: 0.7 });
  assert.ok(Math.abs(answers[1].confidence - 0.7) < 1e-12);
  assert.equal(answers[2].type, "score");
  assert.ok(Math.abs(answers[2].score - 2.9) < 1e-12);
  assert.equal(answers[2].level, 4);
  assert.deepEqual(answers[2].legend, { 0: "a", 1: "b", 2: "c", 3: "d", 4: "e" });
  assert.ok(Math.abs(answers[2].confidence - (1 - 1.1 / 1.2)) < 1e-12);
  const single = startLuxAnswers({
    probs: [[1], [1]],
    questions: [
      { type: "choice", instructions: "q", options: ["only"] },
      { type: "score", instructions: "q", options: ["only"] },
    ],
  });
  assert.equal(single[0].confidence, 1);
  assert.equal(single[1].confidence, 1);
  assert.equal(single[0].choice, "only");
  assert.equal(single[1].score, 0);
});

test("decide replays every recorded fixture case against the reference logits", async () => {
  for (const item of fixture.cases) {
    if (item.error) continue;
    const { session, calls } = fixtureSession(item.forwards);
    const decider = await createStartLuxDecider({
      ort: { Tensor },
      transformers: { AutoTokenizer: { from_pretrained: async () => fixtureTokenizer() } },
      fetchImpl: fixtureFetch(),
      device: "wasm",
      sessionFactory: async (url, options) => {
        assert.match(String(url), new RegExp(`${STARTLUX_DEFAULT_FILE.replace(/\./g, "\\.")}$`));
        assert.deepEqual(options.executionProviders, ["wasm"]);
        return session;
      },
    });
    assert.equal(decider.info.family, "startlux");
    assert.equal(decider.info.model, fixture.model);
    assert.equal(decider.info.revision, fixture.revision);
    assert.equal(decider.info.file, STARTLUX_DEFAULT_FILE);
    assert.equal(decider.info.device, "wasm");
    assert.equal(decider.info.maxLen, STARTLUX_DEFAULT_MAX_LEN);
    assert.deepEqual(decider.info.temperatures, fixture.defaults.temperatures);
    assert.match(decider.info.configSource, /decision_config\.json$/);

    const result = await decider.decide(item.state, item.questions);
    assert.equal(calls(), item.forwards.length, `${item.name}: forward count`);
    assert.equal(result.truncated, false);
    assert.equal(result.length, item.forwards.reduce((total, forward) => total + forward.ids.length, 0));
    assert.deepEqual(result.prompts, item.forwards.map((forward) => forward.prompt));
    assert.ok(result.timings.totalMs >= 0 && result.timings.runMs >= 0);
    assert.equal(result.answers.length, item.answers.length);
    result.answers.forEach((answer, index) => {
      const expected = item.answers[index];
      assert.equal(answer.type, expected.type, `${item.name}[${index}]: type`);
      if (expected.type === "choice") {
        assert.equal(answer.choice, expected.choice, `${item.name}[${index}]: choice`);
        assert.ok(Math.abs(answer.confidence - expected.confidence) < 1e-4);
        for (const [key, value] of Object.entries(expected.probabilities)) {
          assert.ok(Math.abs(answer.probabilities[key] - value) < 1e-4, `${item.name}[${index}]: p(${key})`);
        }
      } else if (expected.type === "noul") {
        assert.ok(Math.abs(answer.noul - expected.noul) < 1e-4);
      } else {
        assert.ok(Math.abs(answer.score - expected.score) < 1e-4);
        assert.equal(answer.level, expected.probabilities
          ? Object.values(expected.probabilities).reduce((best, value, index, values) =>
            value > values[best] ? index : best, 0)
          : answer.level);
        assert.deepEqual(answer.legend, expected.legend);
        assert.ok(Math.abs(answer.confidence - expected.confidence) < 1e-4);
      }
    });
    await decider.dispose();
  }
});

test("decide refuses an over-long prompt with RangeError and never truncates", async () => {
  const item = fixture.cases.find((entry) => entry.error);
  let opened = 0;
  const decider = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: fixtureFetch(),
    device: "wasm",
    maxLen: item.maxLen,
    sessionFactory: async () => { opened += 1; return firstOptionSession(); },
  });
  assert.equal(decider.info.maxLen, item.maxLen);
  await assert.rejects(
    () => decider.decide(item.state, item.questions),
    (error) => error instanceof RangeError && /nothing is truncated/.test(error.message),
  );
  assert.equal(opened, 1);
});

test("decide decodes prompts and falls back to ids when decode fails", async () => {
  const item = fixture.cases.find((entry) => entry.name === "choice-3");
  const { session } = fixtureSession(item.forwards);
  const decider = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => fixtureTokenizer({ decodeThrows: true }) } },
    fetchImpl: fixtureFetch(),
    device: "wasm",
    sessionFactory: async () => session,
  });
  const result = await decider.decide(item.state, item.questions);
  assert.deepEqual(result.prompts, [item.forwards[0].ids.join(" ")]);
});

test("decider falls back to pinned values when the configs are unavailable", async () => {
  const decider = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: async () => ({ ok: false, status: 404 }),
    device: "wasm",
    maxLen: 512,
    sessionFactory: async () => firstOptionSession(),
  });
  assert.equal(decider.info.configSource, null);
  assert.equal(decider.info.maxLen, 512);
  assert.deepEqual(decider.info.temperatures, STARTLUX_TEMPERATURES);
  const result = await decider.decide("state", [
    { type: "choice", instructions: "Pick", options: ["a", "b"], criteria: { a: "A", b: "B" } },
  ]);
  assert.equal(result.answers[0].choice, "a");
  await decider.dispose();
});

test("decider caps maxLen at the checkpoint window and merges decision config", async () => {
  const decision = {
    temperature_by_type: { choice: 2, score: "bad", noul: -1 },
    max_options_per_pass: 3,
    wide_choice: { group: 4, keep: 2, residual: 0.25 },
    letter_token_ids: [1],
  };
  const modelConfig = { text_config: { max_position_embeddings: 2048 } };
  const fetchImpl = async (url) => {
    if (String(url).endsWith(STARTLUX_DECISION_CONFIG_FILE)) return jsonResponse(decision);
    return jsonResponse(modelConfig);
  };
  const roomy = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl,
    device: "wasm",
    maxLen: 4096,
    sessionFactory: async () => firstOptionSession(),
  });
  assert.equal(roomy.info.maxLen, 2048);
  assert.equal(roomy.info.temperatures.choice, 2);
  assert.equal(roomy.info.temperatures.score, STARTLUX_TEMPERATURES.score);
  assert.equal(roomy.info.temperatures.noul, STARTLUX_TEMPERATURES.noul);
  const small = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl,
    device: "wasm",
    maxLen: 100,
    sessionFactory: async () => firstOptionSession(),
  });
  assert.equal(small.info.maxLen, 100);
});

test("decider reads the wide-choice knobs from decision_config", async () => {
  const decision = {
    temperature_by_type: STARTLUX_TEMPERATURES,
    max_options_per_pass: 2,
    wide_choice: { group: 2, keep: 1, residual: 0 },
  };
  const decider = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: async (url) => (String(url).endsWith(STARTLUX_DECISION_CONFIG_FILE)
      ? jsonResponse(decision)
      : jsonResponse({ max_position_embeddings: 4096 })),
    device: "wasm",
    sessionFactory: async () => firstOptionSession(),
  });
  const result = await decider.decide("state", [{
    type: "choice",
    instructions: "Pick",
    options: ["a", "b", "c", "d"],
  }]);
  assert.equal(result.answers[0].choice, "a");
  assert.equal(result.prompts.length, 3);
});

test("decider retries webgpu on wasm once and reports it", async () => {
  const item = fixture.cases.find((entry) => entry.name === "choice-3");
  const { session } = fixtureSession(item.forwards);
  const providers = [];
  const phases = [];
  const decider = await createStartLuxDecider({
    ort: { Tensor, env: { wasm: {} } },
    transformers: { AutoTokenizer: { from_pretrained: async () => fixtureTokenizer() } },
    fetchImpl: fixtureFetch(),
    device: "webgpu",
    wasmPaths: "https://example.test/ort/",
    onProgress: (progress) => phases.push(progress.phase),
    sessionFactory: async (url, options) => {
      providers.push([...options.executionProviders]);
      if (options.executionProviders.includes("webgpu")) throw new Error("no adapter");
      return session;
    },
  });
  assert.deepEqual(providers, [["webgpu", "wasm"], ["wasm"]]);
  assert.match(phases[0], /webgpu unavailable \(no adapter\)/);
  assert.equal(decider.info.device, "webgpu");
  await decider.decide(item.state, item.questions);
  await decider.dispose();
});

test("decider resolves auto to webgpu from the injected scope and survives a missing ort.env", async () => {
  const item = fixture.cases.find((entry) => entry.name === "noul");
  const { session } = fixtureSession(item.forwards);
  let providers = null;
  const decider = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => fixtureTokenizer() } },
    fetchImpl: fixtureFetch(),
    device: "auto",
    scope: { navigator: { gpu: {} } },
    wasmPaths: "/wasm/",
    sessionFactory: async (url, options) => { providers = [...options.executionProviders]; return session; },
  });
  assert.deepEqual(providers, ["webgpu", "wasm"]);
  assert.equal(decider.info.device, "webgpu");
});

test("decider rejects an invalid letter_logits shape", async () => {
  const decider = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: fixtureFetch(),
    device: "wasm",
    sessionFactory: async () => ({
      run: async () => ({ letter_logits: new Tensor("float32", new Float32Array(25), [1, 25]) }),
      release: async () => {},
    }),
  });
  await assert.rejects(
    () => decider.decide("s", [{ type: "noul", instructions: "q" }]),
    /invalid letter_logits shape/);
  const decider2 = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: fixtureFetch(),
    device: "wasm",
    sessionFactory: async () => ({
      run: async () => ({ letter_logits: new Tensor("float32", new Float32Array(52), [2, 26]) }),
      release: async () => {},
    }),
  });
  await assert.rejects(
    () => decider2.decide("s", [{ type: "noul", instructions: "q" }]),
    /invalid letter_logits shape/);
});

test("decider uses the first output when letter_logits is absent", async () => {
  const decider = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: fixtureFetch(),
    device: "wasm",
    sessionFactory: async () => {
      const logits = new Float32Array(26).fill(-1);
      logits[1] = 4;
      return {
        run: async () => ({ logits: new Tensor("float32", logits, [1, 26]) }),
        release: async () => {},
      };
    },
  });
  const result = await decider.decide("s", [{ type: "noul", instructions: "q" }]);
  assert.ok(result.answers[0].noul < 0.5);
});

test("dispose swallows a failing release and tolerates a missing one", async () => {
  const failing = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: fixtureFetch(),
    device: "wasm",
    sessionFactory: async () => ({
      run: async () => ({ letter_logits: new Tensor("float32", new Float32Array(26), [1, 26]) }),
      release: async () => { throw new Error("already gone"); },
    }),
  });
  await failing.dispose();
  const missing = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: fixtureFetch(),
    device: "wasm",
    sessionFactory: async () => ({
      run: async () => ({ letter_logits: new Tensor("float32", new Float32Array(26), [1, 26]) }),
    }),
  });
  await missing.dispose();
});

test("decide serializes overlapping calls", async () => {
  let active = 0;
  let peak = 0;
  let run = 0;
  const order = [];
  const decider = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: fixtureFetch(),
    device: "wasm",
    sessionFactory: async () => ({
      async run() {
        active += 1;
        peak = Math.max(peak, active);
        const tag = run;
        run += 1;
        order.push(`start${tag}`);
        await new Promise((resolve) => setImmediate(resolve));
        order.push(`end${tag}`);
        active -= 1;
        const logits = new Float32Array(26).fill(-1);
        logits[0] = 3;
        return { letter_logits: new Tensor("float32", logits, [1, 26]) };
      },
      release: async () => {},
    }),
  });
  const first = decider.decide("one", [{ type: "noul", instructions: "q" }]);
  const second = decider.decide("two", [{ type: "noul", instructions: "q" }]);
  const [a, b] = await Promise.all([first, second]);
  assert.equal(a.answers[0].type, "noul");
  assert.equal(b.answers[0].type, "noul");
  assert.equal(peak, 1);
  assert.deepEqual(order, ["start0", "end0", "start1", "end1"]);
});

test("decider treats a config fetch failure as absent config", async () => {
  const decider = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: async () => { throw new Error("network down"); },
    device: "wasm",
    sessionFactory: async () => firstOptionSession(),
  });
  assert.equal(decider.info.configSource, null);
  assert.equal(decider.info.maxLen, STARTLUX_DEFAULT_MAX_LEN);
  assert.deepEqual(decider.info.temperatures, STARTLUX_TEMPERATURES);
});

test("a failing session on wasm propagates without a retry", async () => {
  await assert.rejects(
    () => createStartLuxDecider({
      ort: { Tensor },
      transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
      fetchImpl: fixtureFetch(),
      device: "wasm",
      sessionFactory: async () => { throw new Error("graph exploded"); },
    }),
    /graph exploded/);
});

test("decider rejects outputs without usable dims", async () => {
  const decider = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: fixtureFetch(),
    device: "wasm",
    sessionFactory: async () => ({
      run: async () => ({ letter_logits: { data: new Float32Array(26) } }),
      release: async () => {},
    }),
  });
  await assert.rejects(
    () => decider.decide("s", [{ type: "noul", instructions: "q" }]),
    /invalid letter_logits shape/);
});

test("the defaults import onnxruntime-web when none is injected", async () => {
  const decider = await createStartLuxDecider({
    transformers: {
      AutoTokenizer: {
        from_pretrained: async (model, options) => {
          options.progress_callback();
          return charTokenizer();
        },
      },
    },
    fetchImpl: fixtureFetch(),
    device: "wasm",
    sessionFactory: async () => firstOptionSession(),
  });
  const result = await decider.decide("s", [{ type: "noul", instructions: "q" }]);
  assert.equal(result.answers[0].type, "noul");
});

test("decision config values are clamped and invalid wide knobs ignored", async () => {
  const decision = {
    temperature_by_type: null,
    max_options_per_pass: 99,
    wide_choice: { group: 0, keep: 0, residual: 2 },
  };
  const decider = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: async (url) => (String(url).endsWith(STARTLUX_DECISION_CONFIG_FILE)
      ? jsonResponse(decision)
      : jsonResponse({ max_position_embeddings: 8192 })),
    device: "wasm",
    sessionFactory: async () => firstOptionSession(),
  });
  assert.equal(decider.info.maxLen, 8192);
  assert.deepEqual(decider.info.temperatures, STARTLUX_TEMPERATURES);
  const result = await decider.decide("s", [{
    type: "choice",
    instructions: "Pick",
    options: ["a", "b", "c"],
  }]);
  assert.equal(result.answers[0].choice, "a");
});

test("decider retries webgpu without an onProgress callback", async () => {
  let calls = 0;
  const decider = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: fixtureFetch(),
    device: "webgpu",
    sessionFactory: async () => {
      calls += 1;
      if (calls === 1) throw "no adapter";
      return firstOptionSession();
    },
  });
  assert.equal(decider.info.device, "webgpu");
  assert.equal(calls, 2);
});

test("a null scope resolves auto to wasm", async () => {
  let providers = null;
  const decider = await createStartLuxDecider({
    ort: { Tensor },
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl: fixtureFetch(),
    device: "auto",
    scope: null,
    sessionFactory: async (url, options) => { providers = [...options.executionProviders]; return firstOptionSession(); },
  });
  assert.deepEqual(providers, ["wasm"]);
  assert.equal(decider.info.device, "wasm");
});

test("the default session factory omits externalData when the sibling is absent", async () => {
  const created = [];
  const ort = {
    Tensor,
    env: { wasm: {} },
    InferenceSession: {
      create: async (bytes, options) => {
        created.push({ bytes, options });
        return firstOptionSession();
      },
    },
  };
  const fetchImpl = async (url, init) => {
    if (init?.method === "HEAD") return { ok: false, status: 404 };
    if (String(url).endsWith(STARTLUX_DECISION_CONFIG_FILE)) return jsonResponse(fixture.decisionConfig);
    if (String(url).endsWith("config.json")) return jsonResponse(fixture.modelConfig);
    return bytesResponse([4, 5]);
  };
  const decider = await createStartLuxDecider({
    ort,
    transformers: { AutoTokenizer: { from_pretrained: async () => charTokenizer() } },
    fetchImpl,
    device: "wasm",
  });
  await decider.decide("s", [{ type: "noul", instructions: "q" }]);
  assert.equal(created.length, 1);
  assert.equal(created[0].options.externalData, undefined);
  assert.deepEqual(Array.from(created[0].bytes), [4, 5]);
});

test("the default session factory fetches the graph and its external data", async () => {
  const item = fixture.cases.find((entry) => entry.name === "choice-3");
  const created = [];
  const requests = [];
  const phases = [];
  const ort = {
    Tensor,
    env: { wasm: {} },
    InferenceSession: {
      create: async (bytes, options) => {
        created.push({ bytes, options });
        return {
          run: async () => ({ letter_logits: new Tensor("float32", Float32Array.from(item.forwards[0].logits), [1, 26]) }),
          release: async () => {},
        };
      },
    },
  };
  const fetchImpl = async (url, init) => {
    requests.push([String(url), init?.method ?? "GET"]);
    if (init?.method === "HEAD") {
      return String(url).endsWith("_data") ? { ok: true, status: 200 } : { ok: false, status: 404 };
    }
    if (String(url).endsWith(STARTLUX_DECISION_CONFIG_FILE)) return jsonResponse(fixture.decisionConfig);
    if (String(url).endsWith("config.json")) return jsonResponse(fixture.modelConfig);
    if (String(url).endsWith("model_q4.onnx_data")) return bytesResponse([9, 8, 7]);
    return bytesResponse([1, 2, 3]);
  };
  const decider = await createStartLuxDecider({
    ort,
    transformers: { AutoTokenizer: { from_pretrained: async () => fixtureTokenizer() } },
    fetchImpl,
    device: "wasm",
    onProgress: (progress) => phases.push(progress.phase),
  });
  await decider.decide(item.state, item.questions);
  assert.ok(phases.includes("download"));
  assert.equal(created.length, 1);
  assert.deepEqual(Array.from(created[0].bytes), [1, 2, 3]);
  assert.equal(created[0].options.executionProviders[0], "wasm");
  assert.equal(created[0].options.externalData[0].path, "model_q4.onnx_data");
  assert.deepEqual(Array.from(created[0].options.externalData[0].data), [9, 8, 7]);
  assert.ok(requests.some(([url, method]) => method === "HEAD" && url.endsWith("model_q4.onnx.data")));
});
