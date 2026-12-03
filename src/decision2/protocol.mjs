import { softmaxWithTemperature } from "../answers.mjs";
import { argmax } from "../util.mjs";
import {
  DECISION2_NOUL_DESCRIPTIONS, DECISION2_SUFFIX,
} from "./constants.mjs";

export function renderDecision2Content(content) {
  if (typeof content === "string") return content;
  return JSON.stringify(sortKeys(content));
}

function sortKeys(value) {
  if (Array.isArray(value)) return value.map(sortKeys);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(
      Object.keys(value).sort().map((k) => [k, sortKeys(value[k])]));
  }
  return value;
}

export function renderDecision2Options(question) {
  if (question.type === "choice") {
    const criteria = question.criteria ?? {};
    return question.options.map((label) => {
      const d = criteria[label];
      return { key: label, description: d == null || String(d).trim() === "" ? null : String(d) };
    });
  }
  if (question.type === "noul") {
    const criteria = question.criteria ?? {};
    const falseDesc = criteria.false ?? criteria.no ?? DECISION2_NOUL_DESCRIPTIONS.false;
    const trueDesc = criteria.true ?? criteria.yes ?? DECISION2_NOUL_DESCRIPTIONS.true;
    return [
      { key: "false", description: String(falseDesc) },
      { key: "true", description: String(trueDesc) },
    ];
  }
  if (question.type === "score") {
    return question.options.map((rubric, i) => ({ key: String(i), description: String(rubric) }));
  }
  throw new TypeError(`decision2: unsupported question type ${question.type}`);
}

export function buildDecision2Segments(question, stateText) {
  const options = renderDecision2Options(question);
  const segments = [
    `Context:\n${stateText}\n\n`,
    `Task type: ${question.type}\n`,
    `Question:\n${renderDecision2Content(question.instructions)}\n`,
    `Options:`,
  ];
  const optionEnds = [];
  for (const opt of options) {
    const payload = JSON.stringify({ description: opt.description, key: opt.key });
    segments.push(`\n<option>\n${payload}\n</option>`);
    optionEnds.push(segments.length - 1);
  }
  segments.push(`\n\n${DECISION2_SUFFIX}\n`);
  segments.push(`Decision:`);
  return { segments, optionEnds, keys: options.map((o) => o.key) };
}

export function tokenizeDecision2Segments(segments, optionEnds, encode, maxLength) {
  const ids = [];
  const optionPos = [];
  for (let s = 0; s < segments.length; s++) {
    const segIds = encode(segments[s]);
    const start = ids.length;
    ids.push(...segIds);
    if (optionEnds.includes(s)) {
      optionPos.push(start + segIds.length - 1);
    }
    if (ids.length > maxLength) {
      throw new RangeError(
        `decision2: prompt too long (${ids.length} > ${maxLength} tokens)`);
    }
  }
  return { ids, optionPos, answerPos: ids.length - 1 };
}

export function decision2Softmax(logits) {
  return softmaxWithTemperature(logits, 1);
}

export function decision2AnswerFromLogits({ logits, question, keys, scoreBias }) {
  const adjusted = logits.map(Number);
  if (question.type === "score" && scoreBias) {
    const bias = scoreBias[String(keys.length)];
    if (bias) {
      if (bias.length !== adjusted.length) {
        throw new TypeError(
          `decision2: score_bias length ${bias.length} != ${adjusted.length} options`);
      }
      for (let i = 0; i < adjusted.length; i++) adjusted[i] += bias[i];
    }
  }
  const probs = decision2Softmax(adjusted);
  const best = argmax(probs);

  if (question.type === "choice") {
    const probabilities = Object.fromEntries(keys.map((k, i) => [k, probs[i]]));
    return {
      type: "choice", choice: keys[best], index: best,
      probabilities, confidence: Math.max(...probs),
    };
  }
  if (question.type === "noul") {
    const yesIdx = keys.indexOf("true");
    const yes = probs[yesIdx];
    const [noLabel, yesLabel] = question.options;
    return {
      type: "noul", noul: yes,
      probabilities: { [noLabel]: 1 - yes, [yesLabel]: yes },
      confidence: Math.max(yes, 1 - yes),
    };
  }
  const values = keys.map((k) => Number(k));
  const score = probs.reduce((acc, p, i) => acc + p * values[i], 0);
  const probabilities = Object.fromEntries(keys.map((k, i) => [k, probs[i]]));
  return {
    type: "score", score, level: best,
    legend: Object.fromEntries(question.options.map((r, i) => [String(i), r])),
    probabilities, confidence: Math.max(...probs),
  };
}
