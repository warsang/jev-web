import { test } from "node:test";
import assert from "node:assert/strict";
import fc from "fast-check";

import { normalizeQuestions, NOUL_OPTIONS } from "../../src/questions.mjs";

const NUM_RUNS = Number(process.env.FAST_CHECK_NUM_RUNS ?? 100);
const RUNS = { numRuns: NUM_RUNS };

const text = fc.string({ minLength: 1, maxLength: 20 }).map((value) => `q${value}`);

const question = fc.oneof(
  fc.record({
    type: fc.constant("choice"),
    instructions: text,
    count: fc.integer({ min: 2, max: 255 }),
  }),
  fc.record({
    type: fc.constant("score"),
    instructions: text,
    count: fc.integer({ min: 2, max: 10 }),
  }),
  fc.record({
    type: fc.constant("noul"),
    instructions: text,
    count: fc.constant(2),
  }),
);

function materialize(record) {
  return {
    type: record.type,
    instructions: ` ${record.instructions} `,
    options: Array.from({ length: record.count }, (_, index) => `option-${index}`),
  };
}

test("[P-09] normalization is deterministic and keeps question order", () => {
  fc.assert(
    fc.property(fc.array(question, { minLength: 1, maxLength: 6 }), (records) => {
      const raw = records.map(materialize);
      const first = normalizeQuestions(raw);
      const second = normalizeQuestions(raw);
      assert.deepEqual(first, second);
      assert.equal(first.length, raw.length);
      first.forEach((normalized, index) => {
        assert.equal(normalized.type, raw[index].type);
        assert.deepEqual(normalized.options, raw[index].options.map(String));
        assert.equal(normalized.instructions, raw[index].instructions.trim());
      });
    }),
    RUNS,
  );
});

test("[P-10] normalized questions stay inside the declared type bounds", () => {
  fc.assert(
    fc.property(fc.array(question, { minLength: 1, maxLength: 6 }), (records) => {
      for (const normalized of normalizeQuestions(records.map(materialize))) {
        assert.ok(normalized.instructions.length > 0);
        if (normalized.type === "choice") {
          assert.ok(normalized.options.length >= 2 && normalized.options.length <= 255);
        }
        if (normalized.type === "score") {
          assert.ok(normalized.options.length >= 2 && normalized.options.length <= 10);
        }
        if (normalized.type === "noul") {
          assert.equal(normalized.options.length, 2);
        }
      }
    }),
    RUNS,
  );
});

test("[P-11] normalization applies the yes/no default to noul questions without options", () => {
  fc.assert(
    fc.property(
      text,
      fc.option(fc.array(fc.string({ maxLength: 10 }), { minLength: 2, maxLength: 2 }), { nil: undefined }),
      (instructions, supplied) => {
        const questionInput = { type: "noul", instructions };
        if (supplied !== undefined) questionInput.options = supplied;
        const [normalized] = normalizeQuestions([questionInput]);
        assert.deepEqual(normalized.options, supplied === undefined ? NOUL_OPTIONS : supplied.map(String));
      },
    ),
    RUNS,
  );
});
