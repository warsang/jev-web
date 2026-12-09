import { argmax } from "../util.mjs";
import { checkProperty } from "../assurance/monitors.mjs";
import { softmaxWithTemperature } from "../answers.mjs";
import {
  GEMMA_ROUTER_NULL_REGEX,
  GEMMA_ROUTER_NULL_THRESHOLD,
  GEMMA_ROUTER_OPTION_WEIGHT,
  GEMMA_ROUTER_QUERY_PROMPT,
  GEMMA_ROUTER_TEMPERATURE,
} from "./constants.mjs";

export function gemmaRouterCriteriaText(criteria) {
  const value = criteria ?? {};
  return typeof value === "string" ? value : JSON.stringify(value);
}

function gemmaRouterStateText(state) {
  if (state === "" || state === null || state === undefined) return "(empty)";
  if (typeof state === "string") return state;
  if (Array.isArray(state)) return state.length === 0 ? "(empty)" : JSON.stringify(state);
  if (typeof state === "object") {
    return Object.keys(state).length === 0 ? "(empty)" : JSON.stringify(state);
  }
  return JSON.stringify(state);
}

export function renderGemmaRouterQuery(state, question) {
  const raw = question?.instructions ?? "";
  const instructions = typeof raw === "string" ? raw : JSON.stringify(raw);
  return `${GEMMA_ROUTER_QUERY_PROMPT}State: ${gemmaRouterStateText(state)}\nQuestion: ${instructions}`;
}

export function renderGemmaRouterOption(key, description) {
  const text = typeof description === "string"
    ? description
    : JSON.stringify(description);
  const body = description === null || description === undefined || description === ""
    ? String(key)
    : `${key}: ${text}`;
  return `title: none | text: ${body}`;
}

function gemmaRouterQuestionTexts(question) {
  if (question.type === "noul") {
    const criteria = gemmaRouterCriteriaText(question.criteria);
    return {
      keys: ["false", "true"],
      descriptions: [null, null],
      optionTexts: [
        `title: none | text: False / No: does not match (${criteria})`,
        `title: none | text: True / Yes: matches (${criteria})`,
      ],
    };
  }
  if (question.type === "choice" || question.type === "score") {
    const keys = (question.options ?? []).map(String);
    const descriptions = question.type === "choice"
      ? keys.map((key) => question.criteria?.[key] ?? null)
      : keys.map(() => null);
    return {
      keys,
      descriptions,
      optionTexts: keys.map((key, i) => renderGemmaRouterOption(key, descriptions[i])),
    };
  }
  throw new TypeError(`gemma-router: unsupported question type ${question.type}`);
}

export function buildGemmaRouterTexts(state, questions) {
  return questions.map((question) => {
    const { keys, descriptions, optionTexts } = gemmaRouterQuestionTexts(question);
    return {
      question,
      keys,
      descriptions,
      queryText: renderGemmaRouterQuery(state, question),
      optionTexts,
    };
  });
}

export function gemmaRouterSims(queryEmbedding, optionEmbeddings) {
  return optionEmbeddings.map((option) => {
    let total = 0;
    for (let i = 0; i < queryEmbedding.length; i++) total += queryEmbedding[i] * option[i];
    return total;
  });
}

function isNullOption(key, description) {
  return GEMMA_ROUTER_NULL_REGEX.test(String(key))
    || (description !== null && description !== undefined
      && GEMMA_ROUTER_NULL_REGEX.test(String(description)));
}

export function gemmaRouterApplyNullGate({
  keys,
  descriptions = [],
  sims,
  logits,
  temperature = GEMMA_ROUTER_TEMPERATURE,
  nullThreshold = GEMMA_ROUTER_NULL_THRESHOLD,
}) {
  const out = Array.from(logits);
  const K = sims.length;
  if (K <= 2) return out;
  const nullIndices = [];
  for (let i = 0; i < K; i++) {
    if (isNullOption(keys[i], descriptions[i])) nullIndices.push(i);
  }
  if (nullIndices.length === 0) return out;
  const inScope = [];
  for (let i = 0; i < K; i++) {
    if (!nullIndices.includes(i)) inScope.push(sims[i]);
  }
  if (inScope.length === 0) return out;
  const sMax = Math.max(...inScope);
  const sorted = [...inScope].sort((a, b) => b - a);
  const sSecond = sorted.length > 1 ? sorted[1] : sMax;
  const gateScore = sMax + 0.35 * (sMax - sSecond);
  const nullBoost = (nullThreshold - gateScore) / temperature;
  const target = sMax / temperature + nullBoost;
  for (const i of nullIndices) out[i] = target;
  return out;
}

export function gemmaRouterLogits({
  sims,
  headChoiceLogits = null,
  temperature = GEMMA_ROUTER_TEMPERATURE,
}) {
  return sims.map((sim, i) => sim / temperature
    + (headChoiceLogits ? GEMMA_ROUTER_OPTION_WEIGHT * headChoiceLogits[i] : 0));
}

export function gemmaRouterProbabilities(logits) {
  return softmaxWithTemperature(logits, 1);
}

export function gemmaRouterAnswers({
  questions,
  keys,
  probabilities,
  nullProbabilities = [],
}) {
  return checkProperty("P-05", questions.map((question, i) => {
    const p = probabilities[i];
    const questionKeys = keys[i];
    const confidence = Math.max(...p);
    const best = argmax(p);
    if (question.type === "noul") {
      const pTrue = p[questionKeys.indexOf("true")];
      const pFalse = p[questionKeys.indexOf("false")];
      const [noLabel, yesLabel] = question.options;
      return {
        type: "noul",
        noul: pTrue,
        probabilities: { [noLabel]: pFalse, [yesLabel]: pTrue },
        confidence,
      };
    }
    const labels = question.options;
    if (question.type === "score") {
      return {
        type: "score",
        score: p.reduce((total, value, level) => total + value * level, 0),
        level: best,
        probabilities: Object.fromEntries(labels.map((label, j) => [label, p[j]])),
        confidence,
      };
    }
    const choice = questionKeys[best];
    const index = labels.indexOf(choice);
    return {
      type: "choice",
      choice,
      index: index === -1 ? best : index,
      probabilities: Object.fromEntries(labels.map((label, j) => [label, p[j]])),
      confidence,
      nullProbability: nullProbabilities[i] ?? null,
    };
  }));
}
