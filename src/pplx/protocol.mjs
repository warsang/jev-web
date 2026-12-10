import { softmaxWithTemperature } from "../answers.mjs";
import { argmax } from "../util.mjs";
import {
  PPLX_CODES, PPLX_DEFAULT_INSTRUCTIONS, PPLX_ESCAPES,
  PPLX_MARKER, PPLX_NOUL_DESCRIPTIONS, PPLX_SEPARATOR, PPLX_SYSTEM_PROMPT, PPLX_TEMPERATURE,
} from "./constants.mjs";

const ESCAPES = [...PPLX_ESCAPES].sort((a, b) => b.length - a.length);

const CHAT_SYSTEM = (content) => `<|im_start|>system\n${content}<|im_end|>\n`;
const CHAT_USER = (content) => `<|im_start|>user\n${content}`;

function renderPplxJson(value) {
  if (value === null || value === undefined) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "NaN";
  if (typeof value === "string") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(renderPplxJson).join(", ")}]`;
  if (typeof value === "object") {
    const entries = Object.entries(value)
      .map(([key, entry]) => `${JSON.stringify(key)}: ${renderPplxJson(entry)}`);
    return `{${entries.join(", ")}}`;
  }
  throw new TypeError(`pplx: unsupported JSON value ${typeof value}`);
}

export function renderPplxContent(value) {
  return typeof value === "string" ? value : renderPplxJson(value);
}

function escapePplxText(text) {
  let out = text;
  for (const token of ESCAPES) {
    out = out.split(token).join(token.replace(/</g, "\uFF1C").replace(/>/g, "\uFF1E"));
  }
  return out;
}

export function pplxCodeForIndex(index) {
  return PPLX_CODES[index];
}

export function pplxQuestionDef(question) {
  const instructions = question.instructions ?? null;
  if (question.type === "choice") {
    const criteria = question.criteria ?? {};
    return {
      type: "choice",
      instructions,
      criteria: Object.fromEntries(question.options.map((label) => {
        const description = criteria[label];
        return [String(label), description === undefined ? null : description];
      })),
    };
  }
  if (question.type === "noul") {
    const criteria = question.criteria ?? {};
    const no = criteria.false ?? criteria.no;
    const yes = criteria.true ?? criteria.yes;
    const described = {};
    if (no !== undefined && no !== "") described.false = no;
    if (yes !== undefined && yes !== "") described.true = yes;
    return {
      type: "noul",
      instructions,
      ...(Object.keys(described).length ? { criteria: described } : {}),
    };
  }
  if (question.type === "score") {
    return {
      type: "score",
      instructions,
      criteria: question.options.map(renderPplxContent),
    };
  }
  throw new TypeError(`pplx: unsupported question type ${question.type}`);
}

function pplxDefOptions(def) {
  if (def.type === "choice") {
    const entries = Object.entries(def.criteria);
    return [
      entries.map(([key]) => key),
      entries.map(([key, value]) => (value === null ? key : `${key}: ${renderPplxContent(value)}`)),
    ];
  }
  if (def.type === "score") {
    return [
      def.criteria.map((_, index) => String(index)),
      [...def.criteria],
    ];
  }
  const criteria = def.criteria ?? {};
  return [
    ["false", "true"],
    [
      criteria.false === undefined || criteria.false === "" ? PPLX_NOUL_DESCRIPTIONS[0] : criteria.false,
      criteria.true === undefined || criteria.true === "" ? PPLX_NOUL_DESCRIPTIONS[1] : criteria.true,
    ],
  ];
}

export function pplxOptionKeys(def) {
  return pplxDefOptions(def)[0];
}

export function pplxContextText(state) {
  return `${CHAT_SYSTEM(PPLX_SYSTEM_PROMPT)}${CHAT_USER(`State:\n${escapePplxText(renderPplxContent(state))}`)}`;
}

export function pplxQuestionText(def) {
  const [, descriptions] = pplxDefOptions(def);
  if (descriptions.length < 1 || descriptions.length > PPLX_CODES.length) {
    throw new RangeError(`pplx: a question needs 1 to ${PPLX_CODES.length} answer codes`);
  }
  const instructions = def.instructions || PPLX_DEFAULT_INSTRUCTIONS;
  const lines = descriptions.map((text, index) =>
    `${pplxCodeForIndex(index)}: ${escapePplxText(renderPplxContent(text))}`);
  return `Question:\n${escapePplxText(renderPplxContent(instructions))}\nOptions:\n${lines.join("\n")}`;
}

export function buildPplxPrompt(state, questionDef) {
  return `${pplxContextText(state)}${PPLX_SEPARATOR}${pplxQuestionText(questionDef)}${PPLX_MARKER}`;
}

function pplxNormalized(values) {
  const total = values.reduce((acc, value) => acc + value, 0);
  return values.map((value) => value / total);
}

function pplxChoiceAnswer(keys, values) {
  const best = argmax(values);
  const confidence = values.length < 2
    ? 1
    : (values[best] - 1 / values.length) / (1 - 1 / values.length);
  return {
    type: "choice",
    choice: keys[best],
    index: best,
    probabilities: Object.fromEntries(keys.map((key, index) => [key, values[index]])),
    confidence: Math.max(0, Math.min(1, confidence)),
  };
}

function pplxNoulAnswer(question, values) {
  const [noLabel, yesLabel] = question.options;
  return {
    type: "noul",
    noul: values[1],
    probabilities: { [noLabel]: values[0], [yesLabel]: values[1] },
    confidence: Math.max(values[0], values[1]),
  };
}

function pplxScoreAnswer(keys, descriptions, values) {
  const best = argmax(values);
  const midpoint = (values.length - 1) / 2;
  const distance = values.reduce((acc, value, index) => acc + value * Math.abs(index - best), 0);
  const baseline = values.reduce((acc, _, index) => acc + Math.abs(index - midpoint), 0) / values.length;
  return {
    type: "score",
    score: values.reduce((acc, value, index) => acc + value * index, 0),
    level: best,
    legend: Object.fromEntries(keys.map((key, index) => [key, descriptions[index]])),
    probabilities: Object.fromEntries(keys.map((key, index) => [key, values[index]])),
    confidence: Math.max(0, 1 - distance / baseline),
  };
}

export function pplxAnswersFromLogits({ logits, questions, temperature = PPLX_TEMPERATURE }) {
  if (!Array.isArray(logits)) throw new TypeError("pplx: logits must be an array of per-question rows");
  if (!Array.isArray(questions) || logits.length !== questions.length) {
    throw new TypeError("pplx: one readout row per question is required");
  }
  return questions.map((question, index) => {
    const def = pplxQuestionDef(question);
    const [keys, descriptions] = pplxDefOptions(def);
    const row = logits[index];
    if (!Array.isArray(row) || row.length !== keys.length) {
      throw new TypeError(
        `pplx: question ${index} has ${keys.length} options but ${Array.isArray(row) ? row.length : 0} logits`);
    }
    const values = pplxNormalized(softmaxWithTemperature(row, temperature));
    if (def.type === "choice") return pplxChoiceAnswer(keys, values);
    if (def.type === "noul") return pplxNoulAnswer(question, values);
    return pplxScoreAnswer(keys, descriptions, values);
  });
}
