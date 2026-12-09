import { argmax } from "../util.mjs";
import { softmaxWithTemperature } from "../answers.mjs";
import {
  JULIA_DEFAULTS, JULIA_MAX_OPTIONS, JULIA_MAX_LEN, JULIA_MIN_OPTIONS, JULIA_QTYPE,
  JULIA_QTYPE_NAMES,
} from "./constants.mjs";

export function renderJuliaContent(content) {
  if (content === null || content === undefined) return "";
  if (typeof content === "string") return content;
  return pythonJSON(content);
}

function pythonJSON(value) {
  if (Array.isArray(value)) return `[${value.map(pythonJSON).join(", ")}]`;
  if (value && value.constructor === Object) {
    return `{${Object.entries(value)
      .map(([key, item]) => `${JSON.stringify(key)}: ${pythonJSON(item)}`)
      .join(", ")}}`;
  }
  return JSON.stringify(value);
}

export function juliaOptionTexts(question) {
  const options = question?.options;
  if (question?.type === "noul") {
    return Array.isArray(options) && options.length
      ? options.map(String)
      : ["no", "yes"];
  }
  return Array.isArray(options) ? options.map(String) : [];
}

function normalizeJuliaQuestions(questions) {
  if (!Array.isArray(questions) || questions.length === 0) {
    throw new TypeError("julia: questions must be a non-empty array");
  }
  return questions.map((question, i) => {
    const type = question?.type;
    if (JULIA_QTYPE[type] === undefined) {
      throw new TypeError(`julia: questions[${i}].type must be one of ${JULIA_QTYPE_NAMES.join("|")}`);
    }
    const instructions = String(question?.instructions ?? "");
    if (instructions.trim() === "") {
      throw new TypeError(`julia: questions[${i}].instructions is required`);
    }
    const options = juliaOptionTexts(question);
    if (type === "noul") {
      if (options.length !== 2) {
        throw new RangeError(`julia: questions[${i}]: noul takes exactly 2 options`);
      }
    } else if (options.length < JULIA_MIN_OPTIONS || options.length > JULIA_MAX_OPTIONS) {
      throw new RangeError(
        `julia: questions[${i}] has ${options.length} options; Julia supports ${JULIA_MIN_OPTIONS}-${JULIA_MAX_OPTIONS}`);
    }
    if (options.some((option) => option === "")) {
      throw new TypeError(`julia: questions[${i}] has an empty option`);
    }
    return { type, instructions, options };
  });
}

function positiveInteger(value, name) {
  if (!Number.isInteger(value) || value <= 0) {
    throw new TypeError(`julia: ${name} must be a positive integer`);
  }
  return value;
}

export function encodeJuliaQuestions({
  encode,
  stateText,
  questions,
  maxLength = JULIA_MAX_LEN,
  headLength = JULIA_DEFAULTS.headLength,
  padMultiple = JULIA_DEFAULTS.padMultiple,
  clsId,
  sepId,
  markerId,
  markerToken = JULIA_DEFAULTS.markerToken,
}) {
  if (typeof encode !== "function") throw new TypeError("julia: encode must be a function");
  positiveInteger(maxLength, "maxLength");
  positiveInteger(headLength, "headLength");
  positiveInteger(padMultiple, "padMultiple");
  const normalized = normalizeJuliaQuestions(questions);
  const renderedState = renderJuliaContent(stateText);
  const clean = (text) => String(text).replaceAll(markerToken, " ");
  const idsFor = (text) => encode(clean(text));
  const stateTextClean = clean(renderedState);
  const stateIds = idsFor(renderedState);

  const rows = normalized.map((question, i) => {
    const headText = `${question.type} question: ${clean(question.instructions)}`;
    const headIds = encode(headText);
    const optionTexts = question.options.map((option) => ` ${clean(option)}`);
    const optionIds = optionTexts.map((text) => encode(text));
    optionIds.forEach((tokens, j) => {
      if (tokens.length > JULIA_DEFAULTS.optionTokenLimit) {
        throw new RangeError(
          `julia: questions[${i}] option ${j} needs ${tokens.length} tokens, above the ${JULIA_DEFAULTS.optionTokenLimit}-token option limit`);
      }
    });
    let options = optionIds.map((tokens) => [markerId, ...tokens.slice(0, JULIA_DEFAULTS.optionTokenLimit)]);
    let budget = headLength - options.reduce((total, option) => total + option.length, 0);
    if (budget < JULIA_DEFAULTS.minHeadBudget) {
      const perOption = Math.max(
        4, Math.floor((headLength - JULIA_DEFAULTS.minHeadBudget) / options.length));
      options = options.map((option) => option.slice(0, perOption));
      budget = headLength - options.reduce((total, option) => total + option.length, 0);
    }
    if (headIds.length > budget
      || options.some((option, j) => option.length !== optionIds[j].length + 1)) {
      throw new RangeError(
        `julia: questions[${i}] needs ${headIds.length} head tokens for ${options.length} options, above the lossless head budget`);
    }
    const ids = [
      clsId,
      ...headIds.slice(0, Math.max(JULIA_DEFAULTS.minHeadTokens, budget)),
      sepId,
    ];
    const markers = [];
    for (const option of options) {
      markers.push(ids.length);
      ids.push(...option);
    }
    ids.push(sepId);
    const room = maxLength - ids.length - 1;
    if (room < 1) {
      throw new RangeError(
        `julia: questions[${i}] needs ${ids.length + 1} tokens before the state, above max_length=${maxLength}`);
    }
    if (stateIds.length > room) {
      throw new RangeError(
        `julia: state needs ${stateIds.length} tokens, above the ${room} left by question ${i} (no truncation)`);
    }
    ids.push(...stateIds, sepId);
    return {
      type: question.type,
      qtype: JULIA_QTYPE[question.type],
      instructions: question.instructions,
      state: renderedState,
      options: question.options,
      optionTexts,
      optionIds,
      headText,
      headIds,
      stateText: stateTextClean,
      stateIds,
      ids,
      markers,
    };
  });

  const length = Math.max(...rows.map((row) => row.ids.length));
  return {
    rows,
    length,
    paddedLength: Math.ceil(length / padMultiple) * padMultiple,
    truncated: false,
  };
}

export function bufferJuliaBatch(rows, { padMultiple = JULIA_DEFAULTS.padMultiple } = {}) {
  if (!Array.isArray(rows) || rows.length === 0) {
    throw new TypeError("julia: cannot buffer an empty batch");
  }
  positiveInteger(padMultiple, "padMultiple");
  if (rows.some((row) => !Array.isArray(row.markers) || row.markers.length === 0)) {
    throw new TypeError("julia: every row needs at least one marker");
  }
  const B = rows.length;
  const longest = Math.max(...rows.map((row) => row.ids.length));
  const L = Math.ceil(longest / padMultiple) * padMultiple;
  const K = Math.max(...rows.map((row) => row.markers.length));
  const ids = new BigInt64Array(B * L);
  const attentionMask = new BigInt64Array(B * L);
  const markerPos = new BigInt64Array(B * K);
  const markerMask = new Uint8Array(B * K);
  const qtype = new BigInt64Array(B);
  const counts = new Array(B);
  rows.forEach((row, i) => {
    row.ids.forEach((id, t) => {
      ids[i * L + t] = BigInt(id);
      attentionMask[i * L + t] = 1n;
    });
    counts[i] = row.markers.length;
    row.markers.forEach((position, j) => {
      markerPos[i * K + j] = BigInt(position);
      markerMask[i * K + j] = 1;
    });
    qtype[i] = BigInt(row.qtype);
  });
  return {
    B, L, K, length: longest, counts, ids, attentionMask, markerPos, markerMask, qtype,
  };
}

function displayProbabilities(values) {
  const winner = values.indexOf(Math.max(...values));
  if (values[winner] > 0.95
    && values.every((value, i) => i === winner || value < 0.045)) {
    return values.map((_, i) => Number(i === winner));
  }
  const visible = values.map((value) => (value >= 0.01 ? value : 0));
  const total = visible.reduce((sum, value) => sum + value, 0);
  return visible.map((value) => value / total);
}

function juliaProbabilities(logits, count) {
  const values = Array.from({ length: count }, (_, i) => Number(logits[i]));
  return displayProbabilities(softmaxWithTemperature(values, 1));
}

function juliaChoiceAnswer(question, probabilities) {
  const best = argmax(probabilities);
  return {
    type: "choice",
    choice: question.options[best],
    index: best,
    probabilities: Object.fromEntries(
      question.options.map((label, i) => [label, probabilities[i]])),
    confidence: Math.max(...probabilities),
  };
}

function juliaNoulAnswer(question, probabilities) {
  const [noLabel, yesLabel] = question.options;
  return {
    type: "noul",
    noul: probabilities[1],
    probabilities: { [noLabel]: probabilities[0], [yesLabel]: probabilities[1] },
    confidence: Math.max(probabilities[0], probabilities[1]),
  };
}

function juliaScoreAnswer(question, probabilities) {
  return {
    type: "score",
    score: probabilities.reduce((total, value, i) => total + value * i, 0),
    level: argmax(probabilities),
    probabilities: Object.fromEntries(
      question.options.map((label, i) => [label, probabilities[i]])),
    confidence: Math.max(...probabilities),
  };
}

export function juliaAnswersFromLogits({ logits, questions }) {
  if (!Array.isArray(logits)) throw new TypeError("julia: logits must be an array");
  const normalized = normalizeJuliaQuestions(questions);
  if (logits.length !== normalized.length) {
    throw new TypeError(
      `julia: got ${logits.length} logit rows for ${normalized.length} questions`);
  }
  return normalized.map((question, i) => {
    const row = logits[i];
    if (row === null || row === undefined || typeof row.length !== "number") {
      throw new TypeError(`julia: question ${i} has no logit row`);
    }
    if (row.length < question.options.length) {
      throw new TypeError(
        `julia: question ${i} has ${row.length} logits for ${question.options.length} options`);
    }
    const probabilities = juliaProbabilities(row, question.options.length);
    if (question.type === "choice") return juliaChoiceAnswer(question, probabilities);
    if (question.type === "noul") return juliaNoulAnswer(question, probabilities);
    return juliaScoreAnswer(question, probabilities);
  });
}
