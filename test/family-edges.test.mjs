import { test } from "node:test";
import assert from "node:assert/strict";

import { renderBekkoRequest, tokenizeBekkoRequest } from "../src/bekko.mjs";
import { buildLayaSequence, clampTemperature, renderLayaOptions, LAYA_QTYPE } from "../src/laya.mjs";
import { createKevDecider, escapeKevText, packKevSequence } from "../src/kev.mjs";
import {
  buildDecision3Prompt,
  describeDecision3Value,
  normalizeDecision3Question,
  renderDecision3Json,
  DECISION3_DEFAULT_CODES,
  DECISION3_MAX_OPTIONS,
} from "../src/decision3.mjs";

const charEncode = (text) => [...String(text)].map((character) => (character.charCodeAt(0) % 90) + 10);
const layaIds = { cls: 1, sep: 2, mask: 3 };

test("bekko rejects an unsupported question type", () => {
  assert.throws(
    () => renderBekkoRequest({ type: "bogus", instructions: "x", options: ["a", "b"] }, "state"),
    /unsupported question type/,
  );
});

test("bekko tokenization enforces the system budget and truncates documents", () => {
  const question = { type: "noul", instructions: "Is it true?", options: ["no", "yes"] };
  const request = renderBekkoRequest(question, "the state");
  const manifest = {
    query_length: 60,
    document_length: 6,
    cls_token_id: 1,
    sep_token_id: 2,
  };
  assert.throws(() => tokenizeBekkoRequest(request, charEncode, manifest, "x".repeat(40)), /fewer than two/);

  const tokens = tokenizeBekkoRequest(request, charEncode, manifest, "");
  assert.ok(tokens.truncated === true || tokens.truncated === false);
  assert.equal(tokens.prefixIds[0], 1);
  assert.equal(tokens.prefixIds[tokens.prefixIds.length - 1], 2);
  for (const doc of tokens.docIds) assert.ok(doc.length <= 6);
});

test("laya clamps temperatures and renders custom noul wording", () => {
  assert.equal(clampTemperature(Number.NaN), 1);
  assert.equal(clampTemperature(-5), 0.5);
  assert.equal(clampTemperature(999), 5);
  assert.deepEqual(renderLayaOptions({ type: "noul", options: ["bad", "good"] }), ["false: bad", "true: good"]);
});

test("laya rejects too many prefixes and unknown question types", () => {
  assert.throws(
    () =>
      buildLayaSequence({
        encode: charEncode,
        ids: layaIds,
        state: "state",
        question: { type: "choice", instructions: "pick", options: ["a", "b", "c", "d"] },
        maxPrefixes: 3,
      }),
    /exceeds max_prefixes/,
  );
  assert.throws(
    () =>
      buildLayaSequence({
        encode: charEncode,
        ids: layaIds,
        state: "state",
        question: { type: "bogus", instructions: "x", options: ["no", "yes"] },
      }),
    /unsupported question type/,
  );
});

test("laya truncates options and state under a tight budget", () => {
  const sequence = buildLayaSequence({
    encode: charEncode,
    ids: layaIds,
    state: "s".repeat(200),
    question: { type: "choice", instructions: "i".repeat(80), options: ["a".repeat(80), "b".repeat(80)] },
    maxLen: 40,
    headMaxLen: 24,
  });
  assert.equal(sequence.truncated, true);
  assert.ok(sequence.ids.length <= 40);
  assert.ok(sequence.markers.every((marker) => marker < 40));
});

test("kev escapes delimiters and rejects unknown variants", async () => {
  const escaped = escapeKevText("<|end|>");
  assert.ok(!escaped.includes("<|"));
  assert.match(escaped, /end/);
  assert.equal(escapeKevText("plain"), "plain");
  await assert.rejects(createKevDecider({ variant: "9b" }), /unknown variant/);
});

test("kev surfaces a config fetch failure with its cause", async () => {
  const ort = { env: { wasm: {} } };
  const transformers = { AutoTokenizer: { from_pretrained: async () => ({}) } };
  await assert.rejects(
    createKevDecider({
      ort,
      transformers,
      fetchImpl: async () => {
        throw new Error("offline");
      },
    }),
    (error) => error.message.includes("config fetch failed") && error.cause?.message === "offline",
  );
});

test("kev sequence packing rejects a branch that leaves no state room", () => {
  assert.throws(
    () =>
      packKevSequence({
        stateText: "state",
        questions: [{ type: "choice", instructions: "pick", options: ["a", "b"] }],
        encode: (text) => Array.from({ length: 80 }, () => text.length),
        delims: {
          state: 1,
          question: 2,
          option_start: 3,
          option_end: 4,
          decide: 5,
        },
        limits: { max_state_tokens: 8, max_branch_tokens: 4, max_options: 8 },
      }),
    RangeError,
  );
});

test("decision3 renders every JSON value and rejects unsupported ones", () => {
  assert.equal(renderDecision3Json(null), "null");
  assert.equal(renderDecision3Json(true), "true");
  assert.equal(renderDecision3Json(false), "false");
  assert.equal(renderDecision3Json(Number.NaN), "NaN");
  assert.equal(renderDecision3Json("x"), '"x"');
  assert.equal(renderDecision3Json([1, "a"]), '[1, "a"]');
  assert.equal(renderDecision3Json({ a: 1 }), '{"a": 1}');
  assert.equal(describeDecision3Value("plain"), "plain");
  assert.throws(() => renderDecision3Json(() => {}), TypeError);
});

test("decision3 normalization covers choice, noul and score edges", () => {
  assert.throws(
    () => normalizeDecision3Question({ type: "choice", instructions: "x", options: [] }),
    /choice takes 1 to/,
  );
  assert.throws(
    () =>
      normalizeDecision3Question({
        type: "choice",
        instructions: "x",
        options: Array.from({ length: DECISION3_MAX_OPTIONS + 1 }, (_, index) => String(index)),
      }),
    /choice takes 1 to/,
  );
  const choice = normalizeDecision3Question({
    type: "choice",
    instructions: "x",
    options: ["a", "b"],
    criteria: { a: "first" },
  });
  assert.deepEqual(choice.keys, ["a", "b"]);
  assert.deepEqual(choice.rendered.criteria, { a: "first", b: null });

  const noul = normalizeDecision3Question({
    type: "noul",
    instructions: "x",
    criteria: { no: "", yes: "yes it does" },
  });
  assert.deepEqual(noul.rendered.criteria, { true: "yes it does" });

  assert.throws(
    () => normalizeDecision3Question({ type: "score", instructions: "x", options: ["one"] }),
    /score needs/,
  );
  assert.throws(
    () => normalizeDecision3Question({ type: "score", instructions: "x", options: ["same", "same"] }),
    /distinct and nonempty/,
  );
  assert.throws(
    () => normalizeDecision3Question({ type: "bogus", instructions: "x", options: [] }),
    /unsupported question type/,
  );
});

test("decision3 prompt rejects more question codes than the table holds", () => {
  assert.throws(
    () =>
      buildDecision3Prompt(
        "state",
        { type: "choice", instructions: "x", criteria: { a: null, b: null } },
        [DECISION3_DEFAULT_CODES[0]],
      ),
    RangeError,
  );
  assert.match(
    buildDecision3Prompt(null, { type: "noul", instructions: "", criteria: {} }, DECISION3_DEFAULT_CODES),
    /\(empty\)/,
  );
  assert.equal(LAYA_QTYPE.choice, 0);
});
