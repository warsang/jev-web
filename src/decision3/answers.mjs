import { softmaxWithTemperature } from "../answers.mjs";
import { argmax } from "../util.mjs";
import {
  normalizeDecision3Question, renderDecision3Canonical,
} from "./protocol.mjs";

export function decision3ProbsFromLogits({ logits, rowWidth, counts, temperature = 1 }) {
  return counts.map((n, b) => {
    const row = Array.from({ length: n }, (_, k) => {
      const v = Number(logits[b * rowWidth + k]);
      return Number.isFinite(v) ? v : -Infinity;
    });
    return softmaxWithTemperature(row, temperature);
  });
}

export function decision3Confidence(values) {
  if (values.length < 2) return 1;
  const entropy = -values.reduce((acc, p) => (p > 0 ? acc + p * Math.log(p) : acc), 0);
  return Math.max(0, Math.min(1, 1 - entropy / Math.log(values.length)));
}

function decision3ChoiceAnswer(meta, p) {
  const best = argmax(p);
  return {
    type: "choice",
    choice: meta.keys[best],
    index: best,
    probabilities: Object.fromEntries(meta.keys.map((k, j) => [k, p[j]])),
    confidence: decision3Confidence(p),
  };
}

function decision3NoulAnswer(question, p) {
  const pTrue = p[1];
  const pFalse = p[0];
  const [noLabel, yesLabel] = question.options;
  return {
    type: "noul",
    noul: pTrue,
    probabilities: { [noLabel]: pFalse, [yesLabel]: pTrue },
    confidence: Math.max(pTrue, pFalse),
  };
}

function decision3ScoreAnswer(meta, p) {
  const total = p.reduce((a, b) => a + b, 0);
  const values = p.map((v) => v / total);
  return {
    type: "score",
    score: values.reduce((acc, pj, j) => acc + pj * j, 0),
    level: argmax(p),
    legend: Object.fromEntries(meta.keys.map((k, j) => [
      k, renderDecision3Canonical(meta.descriptions[j]),
    ])),
    probabilities: Object.fromEntries(meta.keys.map((k, j) => [k, values[j]])),
    confidence: decision3Confidence(values),
  };
}

export function decision3Answers({ probs, questions }) {
  return questions.map((question, i) => {
    const meta = normalizeDecision3Question(question);
    const p = probs[i];
    if (meta.kind === "choice") return decision3ChoiceAnswer(meta, p);
    if (meta.kind === "noul") return decision3NoulAnswer(question, p);
    return decision3ScoreAnswer(meta, p);
  });
}
