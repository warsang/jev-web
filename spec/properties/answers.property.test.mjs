import { test } from "node:test";
import assert from "node:assert/strict";
import fc from "fast-check";

import { softmaxWithTemperature, answersFromScores } from "../../src/answers.mjs";
import { normalizeQuestions } from "../../src/questions.mjs";
import { argmax } from "../../src/util.mjs";

const NUM_RUNS = Number(process.env.FAST_CHECK_NUM_RUNS ?? 100);
const RUNS = { numRuns: NUM_RUNS };

const finiteLogits = fc.array(
  fc.double({ min: -50, max: 50, noNaN: true, noDefaultInfinity: true }),
  { minLength: 1, maxLength: 32 },
);
const integerLogits = fc.array(fc.integer({ min: -20, max: 20 }), { minLength: 1, maxLength: 32 });
const temperature = fc.double({ min: 0.05, max: 10, noNaN: true, noDefaultInfinity: true });
const scores = fc.array(fc.double({ min: -30, max: 30, noNaN: true, noDefaultInfinity: true }), {
  minLength: 1,
  maxLength: 16,
});
const text = fc.string({ minLength: 1, maxLength: 20 }).map((value) => `q${value}`);

function optionsFor(count) {
  return Array.from({ length: count }, (_, index) => `option-${index}`);
}

const choiceQuestion = fc.record({
  type: fc.constant("choice"),
  instructions: text,
  count: fc.integer({ min: 2, max: 8 }),
});
const scoreQuestion = fc.record({
  type: fc.constant("score"),
  instructions: text,
  count: fc.integer({ min: 2, max: 10 }),
});
const noulQuestion = fc.record({
  type: fc.constant("noul"),
  instructions: text,
  count: fc.constant(2),
});
const anyQuestion = fc.oneof(choiceQuestion, scoreQuestion, noulQuestion);

function materialize(record) {
  return {
    type: record.type,
    instructions: record.instructions,
    options: optionsFor(record.count),
  };
}

function groupsFor(questions) {
  let pair = 0;
  return questions.map((question) => question.options.map(() => pair++));
}

function scoreWindow(values, total) {
  return Array.from({ length: total }, (_, index) => values[index % values.length]);
}

test("[P-01] softmax returns a finite probability distribution", () => {
  fc.assert(
    fc.property(finiteLogits, temperature, (logits, temp) => {
      const probabilities = softmaxWithTemperature(logits, temp);
      assert.equal(probabilities.length, logits.length);
      for (const value of probabilities) {
        assert.ok(Number.isFinite(value), `finite probability, got ${value}`);
        assert.ok(value >= 0 && value <= 1, `probability in [0, 1], got ${value}`);
      }
      const total = probabilities.reduce((sum, value) => sum + value, 0);
      assert.ok(Math.abs(total - 1) < 1e-9, `sums to one, got ${total}`);
    }),
    RUNS,
  );
});

test("[P-02] lower temperature sharpens the maximum of a softmax", () => {
  fc.assert(
    fc.property(integerLogits, temperature, temperature, (logits, first, second) => {
      const hot = Math.max(first, second);
      const cold = Math.min(first, second);
      const hotMax = Math.max(...softmaxWithTemperature(logits, hot));
      const coldMax = Math.max(...softmaxWithTemperature(logits, cold));
      assert.ok(coldMax + 1e-12 >= hotMax, `cold ${coldMax} must not be below hot ${hotMax}`);
    }),
    RUNS,
  );
});

test("[P-03] softmax is invariant under a uniform shift of its logits", () => {
  fc.assert(
    fc.property(finiteLogits, fc.double({ min: -20, max: 20, noNaN: true, noDefaultInfinity: true }), (logits, shift) => {
      const base = softmaxWithTemperature(logits);
      const shifted = softmaxWithTemperature(logits.map((value) => value + shift));
      for (let index = 0; index < base.length; index += 1) {
        assert.ok(Math.abs(base[index] - shifted[index]) < 1e-9);
      }
    }),
    RUNS,
  );
});

test("[P-04] softmax preserves the argmax of its logits", () => {
  fc.assert(
    fc.property(integerLogits, temperature, (logits, temp) => {
      assert.equal(argmax(softmaxWithTemperature(logits, temp)), argmax(logits));
    }),
    RUNS,
  );
});

test("[P-05] every answer carries a probability distribution that sums to one", () => {
  fc.assert(
    fc.property(fc.array(anyQuestion, { minLength: 1, maxLength: 6 }), scores, (records, rawScores) => {
      const questions = normalizeQuestions(records.map(materialize));
      const groups = groupsFor(questions);
      const total = groups.flat().length;
      const answers = answersFromScores(scoreWindow(rawScores, total), { questions, groups });
      assert.equal(answers.length, questions.length);
      for (const answer of answers) {
        const probabilities = Object.values(answer.probabilities);
        const sum = probabilities.reduce((carry, value) => carry + value, 0);
        assert.ok(probabilities.length > 0);
        assert.ok(Math.abs(sum - 1) < 1e-9, `answer probabilities sum to ${sum}`);
        assert.ok(probabilities.every((value) => Number.isFinite(value) && value >= 0 && value <= 1));
      }
    }),
    RUNS,
  );
});

test("[P-06] a choice answer is the option with the highest probability", () => {
  fc.assert(
    fc.property(choiceQuestion, scores, (record, rawScores) => {
      const questions = normalizeQuestions([materialize(record)]);
      const groups = groupsFor(questions);
      const answers = answersFromScores(scoreWindow(rawScores, groups[0].length), { questions, groups });
      const answer = answers[0];
      const probabilities = Object.values(answer.probabilities);
      assert.equal(answer.type, "choice");
      assert.equal(answer.index, argmax(probabilities));
      assert.equal(answer.choice, questions[0].options[answer.index]);
      assert.equal(answer.confidence, Math.max(...probabilities));
    }),
    RUNS,
  );
});

test("[P-07] a score answer stays inside the ordered level range", () => {
  fc.assert(
    fc.property(scoreQuestion, scores, (record, rawScores) => {
      const questions = normalizeQuestions([materialize(record)]);
      const groups = groupsFor(questions);
      const answers = answersFromScores(scoreWindow(rawScores, groups[0].length), { questions, groups });
      const answer = answers[0];
      const probabilities = Object.values(answer.probabilities);
      const expected = probabilities.reduce((sum, value, index) => sum + value * index, 0);
      assert.equal(answer.type, "score");
      assert.ok(answer.score >= 0 && answer.score <= questions[0].options.length - 1);
      assert.ok(Math.abs(answer.score - expected) < 1e-9);
      assert.equal(answer.level, argmax(probabilities));
      assert.equal(answer.confidence, Math.max(...probabilities));
    }),
    RUNS,
  );
});

test("[P-08] a noul answer is the yes probability of a two-option distribution", () => {
  fc.assert(
    fc.property(noulQuestion, scores, (record, rawScores) => {
      const questions = normalizeQuestions([materialize(record)]);
      const groups = groupsFor(questions);
      const answers = answersFromScores(scoreWindow(rawScores, groups[0].length), { questions, groups });
      const answer = answers[0];
      const yes = answer.probabilities[questions[0].options[1]];
      assert.equal(answer.type, "noul");
      assert.equal(answer.noul, yes);
      assert.equal(answer.confidence, Math.max(yes, 1 - yes));
    }),
    RUNS,
  );
});
