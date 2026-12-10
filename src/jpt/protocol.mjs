import { softmaxWithTemperature } from "../answers.mjs";
import { argmax } from "../util.mjs";
import { normalizeQuestions } from "../questions.mjs";
import {
  JPT_ANSWER, JPT_DEFAULT_QUESTION, JPT_DEFAULTS, JPT_INSTRUCTION, JPT_LETTERS, JPT_MAX_OPTIONS,
} from "./constants.mjs";

const LINE_BREAK = /\r\n|[\n\r\v\f\u0085\u2028\u2029]/;

function jptSplitLines(text) {
  if (text === "") return [];
  const lines = text.split(LINE_BREAK);
  if (lines.length > 0 && lines[lines.length - 1] === "") lines.pop();
  return lines;
}

function jptScalar(value) {
  if (value === null || value === undefined) return "None";
  if (value === true) return "True";
  if (value === false) return "False";
  return String(value);
}

export function renderJptContent(value, indent = 0) {
  const pad = "  ".repeat(indent);
  if (typeof value === "string") {
    if (indent === 0) return value;
    const lines = jptSplitLines(value);
    return (lines.length === 0 ? [""] : lines).map((line) => `${pad}${line}`).join("\n");
  }
  if (Array.isArray(value)) {
    return value.map((item) => {
      const body = renderJptContent(item, indent + 1);
      return body.includes("\n") ? `${pad}-\n${body}` : `${pad}- ${body.trim()}`;
    }).join("\n");
  }
  if (value !== null && typeof value === "object") {
    return Object.entries(value).map(([key, item]) => {
      const deep = (item !== null && typeof item === "object")
        || (typeof item === "string" && item.includes("\n"));
      return deep
        ? `${pad}${key}:\n${renderJptContent(item, indent + 1)}`
        : `${pad}${key}: ${jptScalar(item)}`;
    }).join("\n");
  }
  return `${pad}${jptScalar(value)}`;
}

export function jptOptionLetters(count) {
  if (!Number.isInteger(count) || count < 1 || count > JPT_MAX_OPTIONS) {
    throw new RangeError(`jpt: option count must be an integer in 1..${JPT_MAX_OPTIONS}`);
  }
  return JPT_LETTERS.slice(0, count);
}

function jptChoiceTexts(question) {
  const criteria = question.criteria ?? {};
  return question.options.map((label) => {
    const key = JSON.stringify(String(label));
    const description = criteria[String(label)];
    if (description === null || description === undefined) return key;
    return `${key}: ${renderJptContent(description)}`;
  });
}

function jptNoulTexts(question) {
  const criteria = question.criteria ?? {};
  const yes = criteria.true ?? criteria.yes ?? "yes";
  const no = criteria.false ?? criteria.no ?? "no";
  return [`Yes: ${renderJptContent(yes)}`, `No: ${renderJptContent(no)}`];
}

function jptScoreTexts(question) {
  return question.options.map((level, i) => `${i}: ${renderJptContent(level)}`);
}

export function jptQuestionDef(question) {
  const type = question?.type;
  if (type !== "choice" && type !== "score" && type !== "noul") {
    throw new TypeError(`jpt: unsupported question type ${type}`);
  }
  const head = question?.instructions === null || question?.instructions === undefined
    ? JPT_DEFAULT_QUESTION
    : renderJptContent(question.instructions);
  const options = Array.isArray(question?.options) ? question.options.map(String) : [];
  if (type === "noul") {
    return { type, head, keys: ["true", "false"], texts: jptNoulTexts(question) };
  }
  if (options.length < 2 || options.length > JPT_MAX_OPTIONS) {
    throw new RangeError(`jpt: ${type} needs 2 to ${JPT_MAX_OPTIONS} options`);
  }
  if (type === "choice") {
    return { type, head, keys: options, texts: jptChoiceTexts(question) };
  }
  return {
    type,
    head,
    keys: options.map((_, i) => String(i)),
    texts: jptScoreTexts(question),
  };
}

function renderJptUser(text) {
  return `<|im_start|>user\n${text}<|im_end|>\n`;
}

function jptPromptFromDef(state, def, labels) {
  if (def.texts.length > labels.length) {
    throw new RangeError(`jpt: a question needs 1 to ${labels.length} option labels`);
  }
  const lines = def.texts.map((text, i) => `${labels[i]}. ${text}\n`).join("");
  const ask = `${JPT_INSTRUCTION}\n\nQuestion: ${def.head}\nOptions:\n${lines.replace(/\s+$/, "")}`;
  return `${renderJptUser(renderJptContent(state))}${renderJptUser(ask)}`
    + `<|im_start|>assistant\n<think>\n\n</think>\n\n${JPT_ANSWER}`;
}

export function buildJptPrompt(state, question, labels = JPT_LETTERS) {
  return jptPromptFromDef(state, jptQuestionDef(question), labels);
}

export function jptConfidence(values) {
  if (values.length < 2) return 1;
  const entropy = -values.reduce((acc, p) => (p > 0 ? acc + p * Math.log(p) : acc), 0);
  return Math.max(0, Math.min(1, 1 - entropy / Math.log(values.length)));
}

function jptChoiceAnswer(question, def, p) {
  const best = argmax(p);
  return {
    type: "choice",
    choice: def.keys[best],
    index: best,
    probabilities: Object.fromEntries(question.options.map((label, i) => [label, p[i]])),
    confidence: jptConfidence(p),
  };
}

function jptNoulAnswer(question, p) {
  const [noLabel, yesLabel] = question.options;
  return {
    type: "noul",
    noul: p[0],
    probabilities: { [noLabel]: p[1], [yesLabel]: p[0] },
    confidence: Math.max(p[0], p[1]),
  };
}

function jptScoreAnswer(question, p) {
  return {
    type: "score",
    score: p.reduce((acc, value, i) => acc + value * i, 0),
    level: argmax(p),
    legend: Object.fromEntries(question.options.map((level, i) => [String(i), String(level)])),
    probabilities: Object.fromEntries(p.map((value, i) => [String(i), value])),
    confidence: jptConfidence(p),
  };
}

export function jptAnswersFromLogits({ logits, questions, temperature = JPT_DEFAULTS.temperature }) {
  if (!Array.isArray(logits)) throw new TypeError("jpt: logits must be an array");
  const normalized = normalizeQuestions(questions);
  if (logits.length !== normalized.length) {
    throw new TypeError(`jpt: got ${logits.length} logit rows for ${normalized.length} questions`);
  }
  return normalized.map((question, i) => {
    const def = jptQuestionDef(question);
    const row = logits[i];
    if (row === null || row === undefined || typeof row.length !== "number") {
      throw new TypeError(`jpt: question ${i} has no logit row`);
    }
    if (row.length < def.keys.length) {
      throw new TypeError(
        `jpt: question ${i} has ${row.length} logits for ${def.keys.length} options`);
    }
    const values = Array.from({ length: def.keys.length }, (_, k) => Number(row[k]));
    const p = softmaxWithTemperature(values, temperature);
    if (question.type === "choice") return jptChoiceAnswer(question, def, p);
    if (question.type === "noul") return jptNoulAnswer(question, p);
    return jptScoreAnswer(question, p);
  });
}

function jptMetadataList(inputMetadata) {
  if (Array.isArray(inputMetadata)) {
    return inputMetadata.map((meta) => ({
      name: meta?.name, shape: meta?.shape ?? meta?.dims, type: meta?.type,
    }));
  }
  if (inputMetadata !== null && typeof inputMetadata === "object") {
    return Object.entries(inputMetadata).map(([name, meta]) => ({
      name, shape: meta?.shape ?? meta?.dims, type: meta?.type,
    }));
  }
  throw new TypeError("jpt: the session exposes no input metadata");
}

function jptTensorType(name, type) {
  const text = String(type ?? "").toLowerCase();
  if (text.includes("float16")) return "float16";
  if (text.includes("float32") || text.includes("float64") || text.includes("tensor(float)")) return "float32";
  if (text.includes("int64") || text.includes("int32") || text.includes("int8")
    || text.includes("uint8") || text.includes("bool")) {
    return text.includes("int64") ? "int64" : text.includes("int32") ? "int32"
      : text.includes("uint8") ? "uint8" : text.includes("int8") ? "int8" : "bool";
  }
  if (name === "input_ids" || name === "position_ids") return "int64";
  if (name === "seqlens_k" || name === "total_sequence_length") return "int32";
  return "float16";
}

function jptDimSize(dim, { length, batchSize, dims }) {
  if (typeof dim === "number" && Number.isFinite(dim) && dim > 0) return dim;
  const text = String(dim);
  if (/batch/i.test(text)) return batchSize;
  if (/past/i.test(text)) return 0;
  if (Number.isFinite(dims[text])) return dims[text];
  if (/seq|len/i.test(text)) return length;
  throw new TypeError(`jpt: cannot resolve the graph input dimension "${text}"`);
}

function jptZeroData(type, size) {
  const arrays = {
    int64: BigInt64Array,
    int32: Int32Array,
    int8: Int8Array,
    uint8: Uint8Array,
    bool: Uint8Array,
    float32: Float32Array,
    float16: Uint16Array,
  };
  return new arrays[type](size);
}

function jptFilledData(name, size, { ids }) {
  if (name === "input_ids") return BigInt64Array.from(ids, BigInt);
  if (name === "seqlens_k") return Int32Array.of(ids.length - 1);
  if (name === "total_sequence_length") return Int32Array.of(ids.length);
  const sections = 3;
  const data = new BigInt64Array(sections * ids.length);
  for (let s = 0; s < sections; s++) {
    for (let t = 0; t < ids.length; t++) data[s * ids.length + t] = BigInt(t);
  }
  if (data.length !== size) {
    throw new Error(`jpt: position_ids needs ${data.length} values, the graph wants ${size}`);
  }
  return data;
}

export function jptStateInputs(inputMetadata, { ids, batchSize = 1, dims = {} } = {}) {
  if (!Array.isArray(ids) || ids.length === 0) {
    throw new TypeError("jpt: ids must be a non-empty array");
  }
  if (!Number.isInteger(batchSize) || batchSize < 1) {
    throw new TypeError("jpt: batchSize must be a positive integer");
  }
  const length = ids.length;
  const filled = new Set(["input_ids", "position_ids", "seqlens_k", "total_sequence_length"]);
  return jptMetadataList(inputMetadata).map(({ name, shape, type }) => {
    if (typeof name !== "string" || name === "") throw new TypeError("jpt: an input has no name");
    if (!Array.isArray(shape)) throw new TypeError(`jpt: ${name} has no shape metadata`);
    const past = /^past_key_values\..+\.(key|value)$/.test(name) || /^past\..+\.(conv|recurrent)$/.test(name);
    if (!past && !filled.has(name)) throw new TypeError(`jpt: unexpected graph input ${name}`);
    const resolvedDims = shape.map((dim) => jptDimSize(dim, { length, batchSize, dims }));
    const resolved = jptTensorType(name, type);
    const size = resolvedDims.reduce((acc, dim) => acc * dim, 1);
    if (filled.has(name)) {
      if (name === "input_ids" && size !== length) {
        throw new Error(`jpt: input_ids shape [${resolvedDims}] does not fit ${length} tokens`);
      }
      return {
        name, type: resolved, dims: resolvedDims, data: jptFilledData(name, size, { ids }),
      };
    }
    return { name, type: resolved, dims: resolvedDims, data: jptZeroData(resolved, size) };
  });
}
