import {
  DECISION3_DEFAULT_INSTRUCTIONS, DECISION3_MAX_OPTIONS, DECISION3_NOUL_DESCRIPTIONS,
  DECISION3_SCORE_LEVELS, DECISION3_SYSTEM_PROMPT,
} from "./constants.mjs";

const CHAT_HEAD = (system) => `<|im_start|>system\n${system}<|im_end|>\n`;
const CHAT_USER = (user) => `<|im_start|>user\n${user}<|im_end|>\n`;
const CHAT_ASSISTANT = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

export function renderDecision3Json(value) {
  if (value === null) return "null";
  if (value === true) return "true";
  if (value === false) return "false";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "NaN";
  if (typeof value === "string") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(renderDecision3Json).join(", ")}]`;
  if (typeof value === "object") {
    const entries = Object.entries(value)
      .map(([k, v]) => `${JSON.stringify(k)}: ${renderDecision3Json(v)}`);
    return `{${entries.join(", ")}}`;
  }
  throw new TypeError(`decision3: unsupported JSON value ${typeof value}`);
}

export function describeDecision3Value(value) {
  return typeof value === "string" ? value : renderDecision3Json(value);
}

function sortJsonKeys(value) {
  if (Array.isArray(value)) return value.map(sortJsonKeys);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(
      Object.keys(value).sort().map((k) => [k, sortJsonKeys(value[k])]));
  }
  return value;
}

export function renderDecision3Canonical(value) {
  return typeof value === "string" ? value : JSON.stringify(sortJsonKeys(value));
}

function normalizeDecision3Choice(question, instructions) {
  const criteria = question.criteria ?? {};
  const rendered = {
    type: "choice",
    instructions,
    criteria: Object.fromEntries(question.options.map((label) => {
      const d = criteria[label];
      return [String(label), d === undefined ? null : d];
    })),
  };
  const keys = Object.keys(rendered.criteria);
  if (keys.length < 1 || keys.length > DECISION3_MAX_OPTIONS) {
    throw new TypeError(
      `decision3: choice takes 1 to ${DECISION3_MAX_OPTIONS} options`);
  }
  return {
    kind: "choice",
    rendered,
    keys,
    descriptions: keys.map((k) => rendered.criteria[k]),
  };
}

function normalizeDecision3Noul(question, instructions) {
  const criteria = question.criteria ?? {};
  const rendered = { type: "noul", instructions };
  const falseDesc = criteria.false ?? criteria.no;
  const trueDesc = criteria.true ?? criteria.yes;
  if (falseDesc !== undefined || trueDesc !== undefined) {
    rendered.criteria = {
      ...(falseDesc !== undefined && falseDesc !== "" ? { false: falseDesc } : {}),
      ...(trueDesc !== undefined && trueDesc !== "" ? { true: trueDesc } : {}),
    };
  }
  return { kind: "noul", rendered, keys: ["false", "true"], descriptions: [] };
}

function normalizeDecision3Score(question, instructions) {
  const [low, high] = DECISION3_SCORE_LEVELS;
  if (question.options.length < low || question.options.length > high) {
    throw new TypeError(`decision3: score needs ${low}-${high} ordered levels`);
  }
  const levels = question.options.map(describeDecision3Value);
  if (levels.some((t) => !t) || new Set(levels).size !== levels.length) {
    throw new TypeError("decision3: score levels must be distinct and nonempty");
  }
  return {
    kind: "score",
    rendered: {
      type: "choice",
      instructions,
      criteria: Object.fromEntries(levels.map((t) => [t, null])),
    },
    keys: levels.map((_, i) => String(i)),
    descriptions: [...question.options],
  };
}

export function normalizeDecision3Question(question) {
  const instructions = question.instructions ?? null;
  if (question.type === "choice") return normalizeDecision3Choice(question, instructions);
  if (question.type === "noul") return normalizeDecision3Noul(question, instructions);
  if (question.type === "score") return normalizeDecision3Score(question, instructions);
  throw new TypeError(`decision3: unsupported question type ${question.type}`);
}

export function decision3OptionTexts(rendered) {
  if (rendered.type === "choice") {
    return Object.entries(rendered.criteria).map(([key, value]) =>
      value === null ? key : `${key}: ${describeDecision3Value(value)}`);
  }
  const criteria = rendered.criteria ?? {};
  const no = criteria.false || DECISION3_NOUL_DESCRIPTIONS[0];
  const yes = criteria.true || DECISION3_NOUL_DESCRIPTIONS[1];
  return [describeDecision3Value(no), describeDecision3Value(yes)];
}

export function buildDecision3Prompt(state, rendered, codes) {
  const texts = decision3OptionTexts(rendered);
  if (texts.length < 1 || texts.length > codes.length) {
    throw new RangeError(`decision3: a question needs 1 to ${codes.length} codes`);
  }
  const lines = [
    "State:",
    state === null || state === undefined || state === "" ? "(empty)" : describeDecision3Value(state),
    "",
    "Question:",
    describeDecision3Value(rendered.instructions || DECISION3_DEFAULT_INSTRUCTIONS),
    "",
    "Options:",
  ];
  texts.forEach((text, i) => lines.push(`${codes[i]}: ${text}`));
  lines.push("", "Reply with only the code of the best option.");
  return lines.join("\n");
}

export function decision3Messages(state, rendered, codes) {
  return [
    { role: "system", content: DECISION3_SYSTEM_PROMPT },
    { role: "user", content: buildDecision3Prompt(state, rendered, codes) },
  ];
}

export function renderDecision3Chat(system, user) {
  return `${CHAT_HEAD(system)}${CHAT_USER(user)}${CHAT_ASSISTANT}`;
}
