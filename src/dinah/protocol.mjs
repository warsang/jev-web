import { argmax } from "../util.mjs";
import { softmaxWithTemperature } from "../answers.mjs";
import {
  DINAH_DEFAULTS, DINAH_NOUL_DESCRIPTIONS, DINAH_PLATT, DINAH_QTYPE,
  DINAH_TEMPERATURE,
} from "./constants.mjs";

export function renderDinahContent(content) {
  if (content === null || content === undefined) return "";
  if (typeof content === "string") return content.trim();
  return JSON.stringify(sortKeysDeep(content));
}

function compareCodePoints(a, b) {
  const x = Array.from(a);
  const y = Array.from(b);
  for (let i = 0; i < Math.min(x.length, y.length); i++) {
    const cx = x[i].codePointAt(0);
    const cy = y[i].codePointAt(0);
    if (cx !== cy) return cx - cy;
  }
  return x.length - y.length;
}

function sortKeysDeep(value) {
  if (Array.isArray(value)) return value.map(sortKeysDeep);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(
      Object.keys(value)
        .sort(compareCodePoints)
        .map((key) => [key, sortKeysDeep(value[key])]),
    );
  }
  return value;
}

function dinahOptionContents(question) {
  if (question.type === "noul") {
    return [DINAH_NOUL_DESCRIPTIONS.no, question.instructions];
  }
  return question.options;
}

export function encodeDinahQuestions({
  encode,
  stateText,
  questions,
  maxLength = DINAH_DEFAULTS.maxLen,
  padMultiple = DINAH_DEFAULTS.padMultiple,
  clsId = DINAH_DEFAULTS.clsTokenId,
  sepId = DINAH_DEFAULTS.sepTokenId,
  optId = DINAH_DEFAULTS.optTokenId,
}) {
  if (typeof encode !== "function") throw new TypeError("dinah: encode must be a function");
  if (!Array.isArray(questions) || questions.length === 0) {
    throw new TypeError("dinah: the request has no questions");
  }
  if (!Number.isInteger(padMultiple) || padMultiple <= 0) {
    throw new TypeError("dinah: padMultiple must be a positive integer");
  }
  if (!Number.isInteger(maxLength) || maxLength <= 0) {
    throw new TypeError("dinah: maxLength must be a positive integer");
  }

  const idsFor = (content) => {
    const text = renderDinahContent(content);
    return text === "" ? [] : encode(text);
  };
  const stateIds = idsFor(stateText);
  const rows = [];
  for (const question of questions) {
    const qtype = DINAH_QTYPE[question.type];
    if (qtype === undefined) throw new TypeError(`dinah: unsupported question type ${question.type}`);
    const instructionIds = idsFor(question.instructions);
    const optionContents = dinahOptionContents(question);
    if (!Array.isArray(optionContents) || optionContents.length < 2) {
      throw new TypeError("dinah: a question needs at least two options");
    }
    const ids = [clsId, ...instructionIds, sepId, ...stateIds, sepId];
    const optPositions = [];
    const optionIds = [];
    const options = [];
    for (const option of optionContents) {
      const text = renderDinahContent(option);
      const optionTokens = text === "" ? [] : encode(text);
      optPositions.push(ids.length);
      ids.push(optId, ...optionTokens);
      optionIds.push(optionTokens);
      options.push(text);
    }
    if (ids.length > maxLength) {
      throw new RangeError(
        `dinah: request needs ${ids.length} tokens, above max_length=${maxLength} (no truncation)`);
    }
    rows.push({
      type: question.type,
      qtype,
      instructions: renderDinahContent(question.instructions),
      state: renderDinahContent(stateText),
      options,
      optionIds,
      ids,
      optPositions,
    });
  }
  const length = Math.max(...rows.map((row) => row.ids.length));
  return {
    rows,
    length,
    paddedLength: Math.ceil(length / padMultiple) * padMultiple,
    truncated: false,
  };
}

export function packDinahBatch(rows, {
  padId = DINAH_DEFAULTS.padTokenId,
  padMultiple = DINAH_DEFAULTS.padMultiple,
} = {}) {
  if (!Array.isArray(rows) || rows.length === 0) {
    throw new TypeError("dinah: cannot pack an empty batch");
  }
  if (!Number.isInteger(padMultiple) || padMultiple <= 0) {
    throw new TypeError("dinah: padMultiple must be a positive integer");
  }
  const B = rows.length;
  const n = Math.max(...rows.map((row) => row.optPositions.length));
  if (!Number.isInteger(n) || n <= 0) {
    throw new TypeError("dinah: every question needs at least one option");
  }
  const longest = Math.max(...rows.map((row) => row.ids.length));
  const L = Math.ceil(longest / padMultiple) * padMultiple;
  const ids = new BigInt64Array(B * L).fill(BigInt(padId));
  const padMask = new Uint8Array(B * L);
  const optPositions = new BigInt64Array(B * n);
  const optMask = new Uint8Array(B * n);
  const qtype = new BigInt64Array(B);
  rows.forEach((row, i) => {
    row.ids.forEach((id, t) => {
      ids[i * L + t] = BigInt(id);
      padMask[i * L + t] = 1;
    });
    row.optPositions.forEach((position, j) => {
      optPositions[i * n + j] = BigInt(position);
      optMask[i * n + j] = 1;
    });
    qtype[i] = BigInt(row.qtype);
  });
  return { B, L, n, ids, padMask, optPositions, optMask, qtype, length: longest };
}

export function dinahTemperature(qtype, optionCount, table = DINAH_TEMPERATURE) {
  const row = Array.isArray(table) ? table[qtype] : null;
  if (!Array.isArray(row) || row.length === 0) {
    throw new TypeError(`dinah: no temperature row for question type ${qtype}`);
  }
  const index = Math.min(Math.max(optionCount, 2), 9) - 2;
  const value = Number(row[index]);
  if (!Number.isFinite(value) || value <= 0) {
    throw new TypeError(`dinah: invalid temperature ${row[index]} for ${optionCount} options`);
  }
  return value;
}

export function dinahConfidence(confLogit, platt = DINAH_PLATT) {
  const value = Number(confLogit);
  if (!Number.isFinite(value)) throw new TypeError("dinah: confidence logit must be finite");
  const scale = Number(platt?.[0]);
  const shift = Number(platt?.[1]);
  const z = (Number.isFinite(scale) ? scale : 1) * value + (Number.isFinite(shift) ? shift : 0);
  return 1 / (1 + Math.exp(-Math.min(30, Math.max(-30, z))));
}

function dinahChoiceAnswer(question, probs, confidence) {
  const best = argmax(probs);
  return {
    type: "choice",
    choice: question.options[best],
    index: best,
    probabilities: Object.fromEntries(
      question.options.map((label, i) => [label, probs[i]])),
    confidence,
  };
}

function dinahNoulAnswer(question, probs, confidence) {
  const [noLabel, yesLabel] = question.options;
  return {
    type: "noul",
    noul: probs[1],
    probabilities: { [noLabel]: probs[0], [yesLabel]: probs[1] },
    confidence,
  };
}

function dinahScoreAnswer(question, probs, confidence) {
  const best = argmax(probs);
  return {
    type: "score",
    score: probs.reduce((total, p, i) => total + p * i, 0),
    level: best,
    probabilities: Object.fromEntries(
      question.options.map((label, i) => [label, probs[i]])),
    confidence,
  };
}

export function dinahAnswersFromLogits({
  logits,
  confLogits,
  questions,
  temperature = DINAH_TEMPERATURE,
  platt = DINAH_PLATT,
}) {
  if (!Array.isArray(logits)) throw new TypeError("dinah: logits must be an array");
  if (!Array.isArray(confLogits)) throw new TypeError("dinah: confLogits must be an array");
  if (!Array.isArray(questions)) throw new TypeError("dinah: questions must be an array");
  if (logits.length !== questions.length || confLogits.length !== questions.length) {
    throw new TypeError(
      `dinah: got ${logits.length} logit rows and ${confLogits.length} confidences for ${questions.length} questions`);
  }
  return questions.map((question, i) => {
    const row = logits[i];
    if (row === null || row === undefined || typeof row.length !== "number") {
      throw new TypeError(`dinah: question ${i} has no logit row`);
    }
    const build = {
      choice: dinahChoiceAnswer,
      noul: dinahNoulAnswer,
      score: dinahScoreAnswer,
    }[question.type];
    if (build === undefined) {
      throw new TypeError(`dinah: unsupported question type ${question.type}`);
    }
    const count = question.type === "noul" ? 2 : question.options.length;
    if (row.length < count) {
      throw new TypeError(
        `dinah: question ${i} has ${row.length} logits for ${count} options`);
    }
    const values = Array.from({ length: count }, (_, j) => Number(row[j]));
    const probs = softmaxWithTemperature(
      values, dinahTemperature(DINAH_QTYPE[question.type], count, temperature));
    const confidence = dinahConfidence(confLogits[i], platt);
    return build(question, probs, confidence);
  });
}
