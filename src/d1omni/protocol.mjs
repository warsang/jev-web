import { argmax } from "../util.mjs";
import { softmaxWithTemperature } from "../answers.mjs";
import {
  D1OMNI_DEFAULTS, D1OMNI_MARKER, D1OMNI_NOUL_LABELS, D1OMNI_NOUL_TEXT,
  D1OMNI_OPTION_PREFIX, D1OMNI_QTYPE, D1OMNI_RESERVED,
} from "./constants.mjs";

const SPECIAL = /<\|([A-Za-z0-9_]+)\|>/g;

function jsonSpaced(value) {
  if (value === null || value === undefined) return "null";
  if (typeof value === "string") return JSON.stringify(value);
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (Array.isArray(value)) return `[${value.map(jsonSpaced).join(", ")}]`;
  if (typeof value === "object") {
    const entries = Object.entries(value).filter(([, item]) => item !== undefined);
    return `{${entries.map(([key, item]) => `${JSON.stringify(key)}: ${jsonSpaced(item)}`).join(", ")}}`;
  }
  return JSON.stringify(String(value));
}

export function renderD1OmniContent(content) {
  if (typeof content === "string") return content;
  return jsonSpaced(content);
}

export function d1OmniEscape(text) {
  return String(text).replace(SPECIAL, "<\u00a6$1\u00a6>");
}

function d1OmniCriterion(value) {
  return typeof value === "string" ? value : jsonSpaced(value);
}

function d1OmniNoulText(value, fallback) {
  return value === null || value === undefined || value === "" ? fallback : d1OmniCriterion(value);
}

export function d1OmniQuestionType(type) {
  const qtype = D1OMNI_QTYPE[type];
  if (qtype === undefined) throw new TypeError(`d1-omni: unsupported question type ${type}`);
  return qtype;
}

export function d1OmniOptionTexts(question) {
  d1OmniQuestionType(question?.type);
  if (question.type === "choice") {
    const criteria = question.criteria ?? {};
    return question.options.map((label) => {
      const description = criteria[label];
      return description === null || description === undefined || description === ""
        ? label
        : `${label}: ${d1OmniCriterion(description)}`;
    });
  }
  if (question.type === "score") {
    return question.options.map((level, i) => `level ${i}: ${d1OmniCriterion(level)}`);
  }
  const criteria = question.criteria ?? {};
  return [
    `false: ${d1OmniNoulText(criteria.false ?? criteria.no, D1OMNI_NOUL_TEXT.false)}`,
    `true: ${d1OmniNoulText(criteria.true ?? criteria.yes, D1OMNI_NOUL_TEXT.true)}`,
  ];
}

export function d1OmniMarkers({ encode, tokenId, question }) {
  if (typeof encode !== "function") throw new TypeError("d1-omni: encode must be a function");
  if (typeof tokenId !== "function") throw new TypeError("d1-omni: tokenId must be a function");
  const options = d1OmniOptionTexts(question);
  const ids = [
    tokenId(D1OMNI_RESERVED.question),
    ...encode(d1OmniEscape(String(question.instructions ?? ""))),
  ];
  const markers = [];
  for (const text of options) {
    markers.push(ids.length + 1);
    ids.push(
      tokenId(D1OMNI_RESERVED.option),
      tokenId(D1OMNI_MARKER),
      ...encode(d1OmniEscape(`${D1OMNI_OPTION_PREFIX}${text}`)),
      tokenId(D1OMNI_RESERVED.optionEnd),
    );
  }
  ids.push(tokenId(D1OMNI_RESERVED.decide));
  return { ids, markers, options };
}

export function buildD1OmniPrompt({
  encode,
  tokenId,
  bosId,
  state,
  question,
  maxLen = D1OMNI_DEFAULTS.maxLen,
}) {
  if (!Number.isInteger(maxLen) || maxLen <= 0) {
    throw new TypeError("d1-omni: maxLen must be a positive integer");
  }
  const segment = d1OmniMarkers({ encode, tokenId, question });
  const stateIds = [
    tokenId(D1OMNI_RESERVED.state),
    ...encode(d1OmniEscape(renderD1OmniContent(state ?? null))),
  ];
  const ids = [bosId, ...stateIds, ...segment.ids];
  const markers = segment.markers.map((marker) => marker + 1 + stateIds.length);
  if (ids.length > maxLen) {
    throw new RangeError(
      `d1-omni: request needs ${ids.length} tokens, above max_length=${maxLen} (no truncation)`);
  }
  return {
    type: question.type,
    qtype: d1OmniQuestionType(question.type),
    instructions: String(question.instructions ?? ""),
    options: segment.options,
    ids,
    markers,
  };
}

function d1OmniChoiceAnswer(question, probs) {
  const best = argmax(probs);
  return {
    type: "choice",
    choice: question.options[best],
    index: best,
    probabilities: Object.fromEntries(
      question.options.map((label, i) => [label, probs[i]])),
    confidence: Math.max(...probs),
  };
}

function d1OmniNoulAnswer(probs) {
  return {
    type: "noul",
    noul: probs[1],
    probabilities: {
      [D1OMNI_NOUL_LABELS[0]]: probs[0],
      [D1OMNI_NOUL_LABELS[1]]: probs[1],
    },
    confidence: Math.max(...probs),
  };
}

function d1OmniScoreAnswer(question, probs) {
  return {
    type: "score",
    score: probs.reduce((total, p, i) => total + p * i, 0),
    level: argmax(probs),
    legend: Object.fromEntries(question.options.map((level, i) => [String(i), level])),
    probabilities: Object.fromEntries(probs.map((p, i) => [String(i), p])),
    confidence: Math.max(...probs),
  };
}

export function d1OmniAnswersFromLogits({ logits, questions }) {
  if (!Array.isArray(logits)) throw new TypeError("d1-omni: logits must be an array");
  if (!Array.isArray(questions)) throw new TypeError("d1-omni: questions must be an array");
  if (logits.length !== questions.length) {
    throw new TypeError(
      `d1-omni: got ${logits.length} logit rows for ${questions.length} questions`);
  }
  return questions.map((question, i) => {
    const qtype = d1OmniQuestionType(question.type);
    const row = logits[i];
    if (row === null || row === undefined || typeof row.length !== "number") {
      throw new TypeError(`d1-omni: question ${i} has no logit row`);
    }
    const count = qtype === D1OMNI_QTYPE.noul ? 2 : question.options.length;
    if (row.length < count) {
      throw new TypeError(`d1-omni: question ${i} has ${row.length} logits for ${count} options`);
    }
    const probs = softmaxWithTemperature(
      Array.from({ length: count }, (_, j) => Number(row[j])), 1);
    if (qtype === D1OMNI_QTYPE.choice) return d1OmniChoiceAnswer(question, probs);
    if (qtype === D1OMNI_QTYPE.score) return d1OmniScoreAnswer(question, probs);
    return d1OmniNoulAnswer(probs);
  });
}
