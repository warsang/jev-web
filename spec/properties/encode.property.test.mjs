import { test } from "node:test";
import assert from "node:assert/strict";
import fc from "fast-check";

import { buildDecisionInput, typedMarkerIds, DecisionInputTooLongError } from "../../src/encode.mjs";

const NUM_RUNS = Number(process.env.FAST_CHECK_NUM_RUNS ?? 100);
const RUNS = { numRuns: NUM_RUNS };

const markers = { cls: 1, sep: 2, state: 3, question: 4, option: 5 };
const tokenIds = fc.array(fc.integer({ min: 0, max: 999 }), { maxLength: 5 });
const stateIds = fc.array(fc.integer({ min: 0, max: 999 }), { maxLength: 40 });
const question = fc.record({
  instructionIds: tokenIds,
  optionIds: fc.array(tokenIds, { minLength: 2, maxLength: 6 }),
});
const questions = fc.array(question, { minLength: 1, maxLength: 4 });

function expectedLength(state, questionList, maxStateTokens) {
  const capped = Math.min(state.length, maxStateTokens);
  let total = 2 + capped + 1;
  for (const q of questionList) {
    total += 1 + q.instructionIds.length;
    for (const option of q.optionIds) total += 1 + option.length;
  }
  return total;
}

function build(state, questionList, maxStateTokens, maxLen) {
  return buildDecisionInput({ stateIds: state, markers, questions: questionList, maxStateTokens, maxLen });
}

test("[P-12] decision layout bookkeeping matches the emitted token sequence", () => {
  fc.assert(
    fc.property(stateIds, questions, fc.integer({ min: 1, max: 40 }), (state, questionList, maxStateTokens) => {
      const maxLen = expectedLength(state, questionList, maxStateTokens) + 10;
      const input = build(state, questionList, maxStateTokens, maxLen);
      assert.equal(input.seg.length, input.inputIds.length);
      assert.equal(input.length, input.inputIds.length);
      assert.equal(input.pairQ.length, input.totalPairs);
      assert.equal(input.pairOpt.length, input.totalPairs);
      const limit = input.totalPairs + questionList.length;
      for (const slot of input.seg) {
        assert.ok(slot === -1 || (Number.isInteger(slot) && slot >= 0 && slot < limit));
      }
    }),
    RUNS,
  );
});

test("[P-13] option groups address every pair slot exactly once", () => {
  fc.assert(
    fc.property(stateIds, questions, fc.integer({ min: 1, max: 40 }), (state, questionList, maxStateTokens) => {
      const maxLen = expectedLength(state, questionList, maxStateTokens) + 10;
      const input = build(state, questionList, maxStateTokens, maxLen);
      const slots = input.groups.flat();
      assert.deepEqual(slots, Array.from({ length: input.totalPairs }, (_, index) => index));
      assert.equal(input.groups.length, questionList.length);
      input.groups.forEach((group, questionIndex) => {
        assert.equal(group.length, questionList[questionIndex].optionIds.length);
        for (const slot of group) {
          assert.equal(input.pairQ[slot], input.totalPairs + questionIndex);
          assert.equal(input.pairOpt[slot], slot);
        }
      });
    }),
    RUNS,
  );
});

test("[P-14] buildDecisionInput truncates only the state and reports it", () => {
  fc.assert(
    fc.property(stateIds, questions, fc.integer({ min: 1, max: 40 }), (state, questionList, maxStateTokens) => {
      const maxLen = expectedLength(state, questionList, maxStateTokens) + 10;
      const input = build(state, questionList, maxStateTokens, maxLen);
      assert.equal(input.truncated, state.length > maxStateTokens);
      const kept = state.slice(0, maxStateTokens);
      assert.deepEqual(input.inputIds.slice(2, 2 + kept.length), kept);
      assert.equal(input.inputIds[0], markers.cls);
      assert.equal(input.inputIds[1], markers.state);
      assert.equal(input.inputIds[input.inputIds.length - 1], markers.sep);
    }),
    RUNS,
  );
});

test("[P-15] buildDecisionInput throws DecisionInputTooLongError exactly over maxLen", () => {
  fc.assert(
    fc.property(
      stateIds,
      questions,
      fc.integer({ min: 1, max: 40 }),
      fc.integer({ min: -10, max: 20 }),
      (state, questionList, maxStateTokens, slack) => {
        const exact = expectedLength(state, questionList, maxStateTokens);
        const maxLen = exact + slack;
        if (maxLen < exact) {
          assert.throws(() => build(state, questionList, maxStateTokens, maxLen), DecisionInputTooLongError);
        } else {
          assert.equal(build(state, questionList, maxStateTokens, maxLen).length, exact);
        }
      },
    ),
    RUNS,
  );
});

test("[P-16] typed markers must encode to exactly one token id", () => {
  fc.assert(
    fc.property(
      fc.array(fc.array(fc.integer({ min: 0, max: 100 }), { maxLength: 3 }), { minLength: 5, maxLength: 5 }),
      (ids) => {
        const names = ["[STATE]", "[Q]", "[OPT]", "[CLS]", "[SEP]"];
        const byName = new Map(names.map((name, index) => [name, ids[index]]));
        const encode = (name) => byName.get(name);
        if (ids.every((list) => list.length === 1)) {
          assert.deepEqual(typedMarkerIds(encode), {
            cls: ids[3][0],
            sep: ids[4][0],
            state: ids[0][0],
            question: ids[1][0],
            option: ids[2][0],
          });
        } else {
          assert.throws(() => typedMarkerIds(encode), /exactly one token/);
        }
      },
    ),
    RUNS,
  );
});
