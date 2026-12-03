import { softmaxWithTemperature } from "../answers.mjs";
import { argmax } from "../util.mjs";
import {
  STRANDS_ORDINAL_SMOOTHING, STRANDS_TEMPERATURE, STRANDS_TEMPERATURE_BY_KIND,
} from "./constants.mjs";

export function strandsChoiceConfidence(probabilities) {
  const n = probabilities.length;
  if (n <= 1) return 1;
  const pMax = Math.max(...probabilities);
  return Math.min(1, Math.max(0, (n * pMax - 1) / (n - 1)));
}

export function strandsScoreConfidence(
  probabilities, ordinalSmoothing = STRANDS_ORDINAL_SMOOTHING,
) {
  const n = probabilities.length;
  if (n <= 1) return 1;
  const total = probabilities.reduce((a, b) => a + b, 0);
  if (total <= 0) return 0;
  const p = probabilities.map((x) => x / total);
  const mean = p.reduce((acc, pi, i) => acc + i * pi, 0);
  const variance = p.reduce((acc, pi, i) => acc + pi * (i - mean) ** 2, 0);
  const sigma = Math.sqrt(variance);
  const sigmaMax = (n - 1) / 2;
  const sigmaFloor = ordinalSmoothing > 0 ? Math.sqrt(ordinalSmoothing) : 0;
  if (sigmaMax <= sigmaFloor) return sigma <= sigmaFloor ? 1 : 0;
  return Math.min(1, Math.max(0, (sigmaMax - sigma) / (sigmaMax - sigmaFloor)));
}

function strandsChoiceAnswer(rq, probs) {
  const best = argmax(probs);
  return {
    type: "choice",
    choice: rq.slotLabels[best],
    index: best,
    probabilities: Object.fromEntries(rq.slotLabels.map((o, j) => [o, probs[j]])),
    confidence: strandsChoiceConfidence(probs),
  };
}

function strandsScoreAnswer(q, rq, probs, ordinalSmoothing) {
  const byLevel = Object.fromEntries(rq.slotLabels.map((lv, j) => [lv, probs[j]]));
  const ordered = q.options.map((_, j) => byLevel[String(j)]);
  const expected = ordered.reduce((acc, p, j) => acc + p * j, 0);
  return {
    type: "score",
    score: expected,
    level: argmax(ordered),
    probabilities: Object.fromEntries(q.options.map((o, j) => [o, ordered[j]])),
    confidence: strandsScoreConfidence(ordered, ordinalSmoothing),
  };
}

export function strandsAnswersFromLogits({
  logits,
  rowWidth,
  questions,
  rendered,
  temperaturesByKind = STRANDS_TEMPERATURE_BY_KIND,
  temperature = STRANDS_TEMPERATURE,
  ordinalSmoothing = STRANDS_ORDINAL_SMOOTHING,
}) {
  const flat = Array.from(logits, Number);
  const answers = [];
  questions.forEach((q, i) => {
    const rq = rendered[i];
    const k = rq.slotLabels.length;
    if (!Number.isInteger(rowWidth) || rowWidth < k) {
      throw new TypeError(`strands: rowWidth ${rowWidth} < ${k} options`);
    }
    const t = Number(temperaturesByKind[rq.kind] ?? temperature);
    const probs = softmaxWithTemperature(flat.slice(i * rowWidth, i * rowWidth + k), t);

    if (rq.kind === "choice") {
      answers.push(strandsChoiceAnswer(rq, probs));
    } else if (rq.kind === "score") {
      answers.push(strandsScoreAnswer(q, rq, probs, ordinalSmoothing));
    } else {
      const yes = probs[1];
      answers.push({
        type: "noul",
        noul: yes,
        probabilities: { [q.options[0]]: probs[0], [q.options[1]]: probs[1] },
        confidence: Math.max(yes, 1 - yes),
      });
    }
  });
  return answers;
}
