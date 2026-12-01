import { test } from "node:test";
import assert from "node:assert/strict";

import { buildDecisionInput, typedMarkerIds } from "../src/encode.mjs";
import { normalizeQuestions } from "../src/questions.mjs";
import {
  registerDecisionFamily,
  createDecisionRuntime,
  getDecisionFamily,
} from "../src/registry.mjs";
import {
  loadModelConfig,
  resolveDevice,
  resolveDtype,
  DEFAULT_MARKERS,
  DEFAULT_TEMPERATURE,
  DEFAULT_MAX_STATE_TOKENS,
  DEFAULT_MAX_LEN,
} from "../src/config.mjs";
import { now } from "../src/util.mjs";

const markers = { cls: 1, sep: 2, state: 3, question: 4, option: 5 };

test("buildDecisionInput rejects malformed layouts", () => {
  assert.throws(
    () => buildDecisionInput({ stateIds: "x", markers, questions: [] }),
    /stateIds must be an array/,
  );
  assert.throws(
    () => buildDecisionInput({ stateIds: [], markers, questions: [] }),
    /questions must be a non-empty array/,
  );
  assert.throws(
    () =>
      buildDecisionInput({
        stateIds: [],
        markers: { cls: 1, sep: 2, state: 3, question: 4 },
        questions: [{ instructionIds: [], optionIds: [[1]] }],
      }),
    /markers\.option/,
  );
  assert.throws(
    () => buildDecisionInput({ stateIds: [], markers: { ...markers, cls: 1.5 }, questions: [{ instructionIds: [], optionIds: [[1]] }] }),
    /markers\.cls/,
  );
});

test("typedMarkerIds rejects missing and multi-token markers", () => {
  assert.throws(() => typedMarkerIds(() => undefined), /exactly one token/);
  assert.throws(() => typedMarkerIds(() => [1, 2]), /exactly one token/);
  assert.throws(() => typedMarkerIds(() => "single"), /exactly one token/);
});

test("normalizeQuestions rejects every invalid shape", () => {
  assert.throws(() => normalizeQuestions([]), /non-empty array/);
  assert.throws(() => normalizeQuestions([{ type: "bogus", instructions: "x" }]), /type must be/);
  assert.throws(() => normalizeQuestions([{ type: "noul", instructions: " " }]), /instructions is required/);
  assert.throws(
    () => normalizeQuestions([{ type: "noul", instructions: "x", options: ["a"] }]),
    /exactly 2 options/,
  );
  assert.throws(
    () => normalizeQuestions([{ type: "choice", instructions: "x", options: ["a"] }]),
    /at least 2 options/,
  );
  assert.throws(
    () =>
      normalizeQuestions([
        { type: "choice", instructions: "x", options: Array.from({ length: 256 }, (_, index) => String(index)) },
      ]),
    /at most 255 options/,
  );
  assert.throws(
    () =>
      normalizeQuestions([
        { type: "score", instructions: "x", options: Array.from({ length: 11 }, (_, index) => String(index)) },
      ]),
    /2-10 ordered levels/,
  );
});

test("registry lookup is total and an empty fallback is an error", async () => {
  assert.equal(getDecisionFamily("does-not-exist"), null);
  assert.throws(() => registerDecisionFamily(undefined, { create() {} }), /id is required/);
  await assert.rejects(createDecisionRuntime({ family: null, fallback: [] }), /no family could be created/);
});

test("loadModelConfig repairs a partial or malformed model config", async () => {
  const cfg = await loadModelConfig({
    fetchImpl: async () => ({
      ok: true,
      json: async () => ({
        temperature: "hot",
        markers: ["a"],
        max_state_tokens: "many",
        max_len: null,
        pool: 3,
      }),
    }),
  });
  assert.equal(cfg.temperature, DEFAULT_TEMPERATURE);
  assert.deepEqual(cfg.markers, DEFAULT_MARKERS);
  assert.equal(cfg.maxStateTokens, DEFAULT_MAX_STATE_TOKENS);
  assert.equal(cfg.maxLen, DEFAULT_MAX_LEN);
  assert.equal(cfg.pool, "span");
  assert.equal(cfg.source, "model");
});

test("normalizeQuestions keeps criteria and the rendered field id", () => {
  const [question] = normalizeQuestions([
    { type: "noul", instructions: "x", criteria: "be careful", id: 7 },
  ]);
  assert.equal(question.criteria, "be careful");
  assert.equal(question.id, "7");
});

test("resolveDevice and resolveDtype default to the wasm path", () => {
  assert.equal(resolveDevice(), "wasm");
  assert.equal(resolveDtype("wasm"), "q4");
});

test("now falls back to Date.now without a performance clock", () => {
  const saved = globalThis.performance;
  try {
    delete globalThis.performance;
    assert.ok(Number.isFinite(now()));
  } finally {
    globalThis.performance = saved;
  }
});
