import { argmax } from "../util.mjs";
import { softmaxWithTemperature } from "../answers.mjs";
import {
  STARTLUX_ANNOTATE_MIN, STARTLUX_LETTERS, STARTLUX_MAX_LEVELS,
  STARTLUX_MAX_OPTIONS, STARTLUX_NOUL_INSTRUCTIONS, STARTLUX_SYSTEM,
  STARTLUX_THINK_OFF_SUFFIX, STARTLUX_WIDE_CHOICE,
} from "./constants.mjs";

const STARTLUX_BARE =
  /^(?:\(?[A-Za-z][).]?|\(?\d{1,3}[).]?|option[_ ]?\d{1,3}|opt[_ ]?\d{1,3})$/i;

const isPlainObject = (value) =>
  value !== null && typeof value === "object" && !Array.isArray(value);

export function renderStartLuxJson(value) {
  if (value === null || value === undefined) return "null";
  if (typeof value === "string") return JSON.stringify(value);
  if (typeof value === "number") return String(value);
  if (typeof value === "boolean") return value ? "true" : "false";
  if (Array.isArray(value)) return `[${value.map(renderStartLuxJson).join(", ")}]`;
  return `{${Object.entries(value)
    .map(([key, entry]) => `${JSON.stringify(key)}: ${renderStartLuxJson(entry)}`)
    .join(", ")}}`;
}

export function annotateStartLuxIndices(value, minLen = STARTLUX_ANNOTATE_MIN) {
  if (Array.isArray(value)) {
    if (value.length >= minLen) {
      return value.map((entry, index) => (isPlainObject(entry)
        ? { _index: index, ...annotateStartLuxIndices(entry, minLen) }
        : { _index: index, value: annotateStartLuxIndices(entry, minLen) }));
    }
    return value.map((entry) => annotateStartLuxIndices(entry, minLen));
  }
  if (isPlainObject(value)) {
    return Object.fromEntries(Object.entries(value)
      .map(([key, entry]) => [key, annotateStartLuxIndices(entry, minLen)]));
  }
  return value;
}

export function renderStartLuxState(state) {
  if (typeof state === "string") return state;
  if (state === null || state === undefined) return "";
  if (Array.isArray(state) && state.length === 0) return "";
  if (isPlainObject(state) && Object.keys(state).length === 0) return "";
  return renderStartLuxJson(annotateStartLuxIndices(state));
}

export function startLuxValueText(value) {
  if (value === null || value === undefined) return null;
  const text = (typeof value === "string" ? value : renderStartLuxJson(value)).trim();
  return text || null;
}

function startLuxCriterion(criteria, key) {
  if (!isPlainObject(criteria)) return null;
  return startLuxValueText(criteria[key]);
}

export function startLuxQuestionDef(question) {
  const type = question?.type;
  if (type !== "choice" && type !== "score" && type !== "noul") {
    throw new TypeError(`startlux: unsupported question type ${type}`);
  }
  const instructions = startLuxValueText(question.instructions) ?? "";
  if (type === "noul") {
    const criteria = question.criteria ?? {};
    return {
      type,
      instructions: instructions || STARTLUX_NOUL_INSTRUCTIONS,
      options: [
        { id: "true", criterion: startLuxCriterion(criteria, "true") },
        { id: "false", criterion: startLuxCriterion(criteria, "false") },
      ],
    };
  }
  const options = (question.options ?? []).map(String);
  if (type === "score") {
    return {
      type,
      instructions,
      options: options.map((level, index) => ({
        id: String(index),
        criterion: startLuxValueText(level),
      })),
    };
  }
  return {
    type,
    instructions,
    options: options.map((label) => ({
      id: label,
      criterion: startLuxCriterion(question.criteria, label),
    })),
  };
}

export function startLuxOptionLines(def) {
  const order = def.options.map((option) => option.id);
  const criteria = new Map(def.options.map((option) => [option.id, option.criterion ?? null]));
  const hide = def.type === "choice"
    && order.every((id) => STARTLUX_BARE.test(id))
    && order.every((id) => criteria.get(id));
  return order.map((id, index) => {
    const name = def.type === "noul" ? (id === "true" ? "yes" : "no") : id;
    const criterion = criteria.get(id);
    let body;
    if (hide) body = criterion;
    else if (criterion === null || !criterion.trim() || normalizeStartLuxName(criterion) === normalizeStartLuxName(name)) {
      body = name;
    } else body = `${name}: ${criterion}`;
    return `${STARTLUX_LETTERS[index]}) ${body}`;
  });
}

function normalizeStartLuxName(value) {
  return String(value).replace(/[\s_-]+/g, " ").trim().toLowerCase();
}

export function validateStartLuxDef(def) {
  if (def === null || typeof def !== "object") {
    throw new TypeError("startlux: a question definition must be an object");
  }
  if (def.type !== "choice" && def.type !== "score" && def.type !== "noul") {
    throw new TypeError(`startlux: unknown question type ${JSON.stringify(def.type)}`);
  }
  if (typeof def.instructions !== "string" || !def.instructions.trim()) {
    throw new TypeError("startlux: instructions are required for choice and score questions");
  }
  const options = def.options;
  if (!Array.isArray(options) || options.length < 2 || options.length > STARTLUX_MAX_OPTIONS) {
    const count = Array.isArray(options) ? options.length : options;
    throw new RangeError(`startlux: a question needs 2 to ${STARTLUX_MAX_OPTIONS} options in one pass, got ${count}`);
  }
  const ids = [];
  for (const option of options) {
    const id = option?.id;
    if (typeof id !== "string" || !id.trim() || id.includes("\n") || id.includes("\r") || id.length > 200) {
      throw new TypeError(
        `startlux: bad option id ${JSON.stringify(id)}: ids must be non-empty single-line strings of at most 200 characters`);
    }
    if (option.criterion !== null && option.criterion !== undefined && typeof option.criterion !== "string") {
      throw new TypeError("startlux: an option description must be a string or null");
    }
    ids.push(id);
  }
  if (new Set(ids).size !== ids.length) throw new TypeError("startlux: duplicate option id");
  if (def.type === "noul" && !(ids.length === 2 && ids.includes("true") && ids.includes("false"))) {
    throw new TypeError("startlux: yes/no options must be 'true' and 'false'");
  }
  if (def.type === "score" && (ids.length < 2 || ids.length > STARTLUX_MAX_LEVELS)) {
    throw new RangeError(`startlux: a score question needs 2 to ${STARTLUX_MAX_LEVELS} levels, got ${ids.length}`);
  }
  return ids;
}

export function renderStartLuxChat(system, user) {
  return `<|im_start|>system\n${String(system).trim()}<|im_end|>\n`
    + `<|im_start|>user\n${String(user).trim()}<|im_end|>\n`
    + `<|im_start|>assistant\n${STARTLUX_THINK_OFF_SUFFIX}`;
}

export function buildStartLuxPrompt(state, def) {
  validateStartLuxDef(def);
  const stateText = renderStartLuxState(state);
  const evidence = stateText.trim() ? stateText : "(none)";
  const content = `Evidence:\n${evidence}\n\nQuestion: ${def.instructions.trim()}`
    + `\nOptions:\n${startLuxOptionLines(def).join("\n")}`;
  return renderStartLuxChat(STARTLUX_SYSTEM, content);
}

export function startLuxLetterIndex(letter) {
  const text = String(letter).toUpperCase();
  return text.length === 1 ? STARTLUX_LETTERS.indexOf(text) : -1;
}

export function startLuxProbabilities(logits, temperature = 1) {
  return softmaxWithTemperature(Array.from(logits), temperature);
}

export function startLuxWideGroups(keys, group = STARTLUX_WIDE_CHOICE.group) {
  if (!Array.isArray(keys) || keys.length === 0) throw new TypeError("startlux: wide choice needs options");
  if (!Number.isInteger(group) || group < 1) throw new RangeError("startlux: the wide-choice group size must be positive");
  const count = Math.ceil(keys.length / group);
  const size = Math.floor(keys.length / count);
  const extra = keys.length % count;
  const groups = [];
  let start = 0;
  for (let index = 0; index < count; index++) {
    const end = start + size + (index < extra ? 1 : 0);
    groups.push(keys.slice(start, end));
    start = end;
  }
  return groups;
}

export function startLuxWideChoice(keys, groupProbs, {
  group = STARTLUX_WIDE_CHOICE.group,
  keep = STARTLUX_WIDE_CHOICE.keep,
  maxOptions = STARTLUX_MAX_OPTIONS,
} = {}) {
  const groups = startLuxWideGroups(keys, group);
  if (!Array.isArray(groupProbs) || groupProbs.length !== groups.length) {
    throw new TypeError(`startlux: wide choice needs ${groups.length} group read-outs`);
  }
  const first = {};
  const finalists = [];
  groups.forEach((groupKeys, index) => {
    const probs = groupProbs[index];
    if (!Array.isArray(probs) || probs.length !== groupKeys.length) {
      throw new TypeError(`startlux: group ${index} needs ${groupKeys.length} probabilities`);
    }
    groupKeys.forEach((key, slot) => { first[key] = probs[slot]; });
    const ranked = groupKeys
      .map((key, slot) => [key, probs[slot]])
      .sort((a, b) => b[1] - a[1])
      .slice(0, keep)
      .map(([key]) => key);
    finalists.push(...ranked);
  });
  const capped = finalists.length > maxOptions
    ? [...finalists].sort((a, b) => first[b] - first[a]).slice(0, maxOptions)
    : finalists;
  return { groups, first, finalists: capped };
}

export function startLuxCombineWide(first, finalists, finalProbs, residual = STARTLUX_WIDE_CHOICE.residual) {
  const final = new Map(finalists.map((key, index) => [key, Number(finalProbs[index])]));
  const rest = Object.keys(first).filter((key) => !final.has(key));
  const mass = rest.reduce((total, key) => total + first[key], 0) || 1;
  const dist = {};
  for (const key of finalists) dist[key] = final.get(key) * (1 - residual);
  for (const key of rest) dist[key] = residual * first[key] / mass;
  const total = Object.values(dist).reduce((sum, value) => sum + value, 0);
  for (const key of Object.keys(dist)) dist[key] /= total;
  return dist;
}

function startLuxChoiceConfidence(probs) {
  const count = probs.length;
  if (count < 2) return 1;
  return Math.min(1, Math.max(0, (count * Math.max(...probs) - 1) / (count - 1)));
}

function startLuxScoreConfidence(probs) {
  const count = probs.length;
  const best = argmax(probs);
  const spread = probs.reduce((total, value, index) => total + value * Math.abs(index - best), 0);
  let even = 0;
  for (let index = 0; index < count; index++) even += Math.abs(index - (count - 1) / 2);
  even /= count;
  return even ? Math.max(0, 1 - spread / even) : 1;
}

export function startLuxAnswers({ probs, questions }) {
  return questions.map((question, index) => {
    const def = startLuxQuestionDef(question);
    const p = probs[index];
    if (def.type === "noul") {
      const [noLabel, yesLabel] = question.options;
      const pTrue = p[def.options.findIndex((option) => option.id === "true")];
      return {
        type: "noul",
        noul: pTrue,
        probabilities: { [noLabel]: p[def.options.findIndex((option) => option.id === "false")], [yesLabel]: pTrue },
        confidence: Math.max(pTrue, 1 - pTrue),
      };
    }
    if (def.type === "score") {
      return {
        type: "score",
        score: p.reduce((total, value, level) => total + value * level, 0),
        level: argmax(p),
        legend: Object.fromEntries(question.options.map((level, slot) => [String(slot), level])),
        probabilities: Object.fromEntries(p.map((value, slot) => [String(slot), value])),
        confidence: startLuxScoreConfidence(p),
      };
    }
    const best = argmax(p);
    return {
      type: "choice",
      choice: def.options[best].id,
      index: best,
      probabilities: Object.fromEntries(def.options.map((option, slot) => [option.id, p[slot]])),
      confidence: startLuxChoiceConfidence(p),
    };
  });
}
