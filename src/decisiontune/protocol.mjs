import { argmax } from "../util.mjs";
import { softmaxWithTemperature } from "../answers.mjs";
import {
  DECISIONTUNE_MAX_LEN, DECISIONTUNE_SPECIAL_TOKENS,
} from "./constants.mjs";

function compactJson(value) {
  return JSON.stringify(value) ?? "null";
}

export function cleanDecisionTuneText(text) {
  return DECISIONTUNE_SPECIAL_TOKENS.reduce(
    (acc, token) => acc.split(token).join(" "),
    String(text ?? ""),
  );
}

export function renderDecisionTuneContent(content) {
  return typeof content === "string" ? content : compactJson(content);
}

export function renderDecisionTuneState(state) {
  if (state === null || state === undefined) return "";
  if (typeof state === "string") return state;
  if (typeof state === "object" && !Array.isArray(state)) {
    return Object.entries(state)
      .map(([key, value]) =>
        `${key}: ${typeof value === "string" ? value : compactJson(value)}`)
      .join(" | ");
  }
  return compactJson(state);
}

export function renderDecisionTuneOption(key, description) {
  if (typeof description === "string" && description.trim()) return description;
  if (description !== null && description !== undefined && description !== "") {
    return compactJson(description);
  }
  return String(key).replaceAll("_", " ");
}

function optionTexts(question) {
  if (question.type === "noul") {
    const [noText, yesText] = question.options;
    return [yesText, noText];
  }
  if (question.type === "choice") {
    const criteria = question.criteria ?? {};
    return question.options.map((label) =>
      renderDecisionTuneOption(label, criteria[label] ?? null));
  }
  return question.options.map((level) => renderDecisionTuneOption(level, level));
}

export function encodeDecisionTuneQuestion({
  encode,
  state,
  question,
  clsId,
  sepId,
  maskId,
  maxLen = DECISIONTUNE_MAX_LEN,
}) {
  const instructions = renderDecisionTuneContent(question.instructions);
  const stateText = renderDecisionTuneState(state);
  const options = optionTexts(question);
  const ids = [clsId, ...encode(cleanDecisionTuneText(instructions)), sepId];
  const positions = [];
  for (const text of options) {
    positions.push(ids.length);
    ids.push(maskId, ...encode(cleanDecisionTuneText(text)));
  }
  ids.push(sepId, ...encode(cleanDecisionTuneText(stateText)), sepId);
  if (ids.length > maxLen) {
    throw new RangeError(
      `decisiontune: sequence of ${ids.length} tokens exceeds the ${maxLen}-token context limit`);
  }
  return { ids, positions, length: ids.length, stateText, optionTexts: options };
}

function choiceAnswer(question, probs) {
  const best = argmax(probs);
  return {
    type: "choice",
    choice: question.options[best],
    index: best,
    probabilities: Object.fromEntries(
      question.options.map((label, j) => [label, probs[j]])),
    confidence: probs[best],
  };
}

function scoreAnswer(question, probs) {
  const level = argmax(probs);
  return {
    type: "score",
    score: probs.reduce((acc, p, j) => acc + p * j, 0),
    level,
    legend: Object.fromEntries(question.options.map((label, j) => [String(j), label])),
    probabilities: Object.fromEntries(probs.map((p, j) => [String(j), p])),
    confidence: probs[level],
  };
}

function noulAnswer(question, probs) {
  const [noLabel, yesLabel] = question.options;
  return {
    type: "noul",
    noul: probs[0],
    probabilities: { [noLabel]: probs[1], [yesLabel]: probs[0] },
    confidence: Math.max(...probs),
  };
}

export function decisionTuneAnswersFromLogits({ logits, questions }) {
  return questions.map((question, i) => {
    const row = logits[i];
    if (!Array.isArray(row) || row.length === 0) {
      throw new TypeError(`decisiontune: question ${i} has no logits`);
    }
    if (row.length !== question.options.length) {
      throw new TypeError(
        `decisiontune: question ${i} has ${question.options.length} options but ${row.length} logits`);
    }
    const probs = softmaxWithTemperature(row, 1);
    if (question.type === "choice") return choiceAnswer(question, probs);
    if (question.type === "noul") return noulAnswer(question, probs);
    return scoreAnswer(question, probs);
  });
}
