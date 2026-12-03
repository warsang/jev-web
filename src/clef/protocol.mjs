import { argmax } from "../util.mjs";
import {
  CLEF_DEFAULT_MAX_LEN, CLEF_NOUL_DESCRIPTIONS, CLEF_QTYPE, CLEF_SYSTEM_PROMPT,
} from "./constants.mjs";

const CLEF_PREFIX = (system) =>
  `<|im_start|>system\n${system}<|im_end|>\n<|im_start|>user\nSTATE:\n`;
const CLEF_SUFFIX =
  "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:";

export function renderClefContent(content) {
  if (typeof content === "string") return content;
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
        .map((k) => [k, sortKeysDeep(value[k])]),
    );
  }
  return value;
}

export function clefQuestionOptions(question) {
  if (question.type === "noul") {
    const c = question.criteria ?? {};
    const trueDesc = c.true ?? c.yes ?? CLEF_NOUL_DESCRIPTIONS.true;
    const falseDesc = c.false ?? c.no ?? CLEF_NOUL_DESCRIPTIONS.false;
    return { keys: ["true", "false"], descriptions: [trueDesc, falseDesc] };
  }
  if (question.type === "choice") {
    const descriptions = question.criteria ?? {};
    const entries = question.options
      .map((label) => [String(label), descriptions[label]]);
    entries.sort((a, b) => compareCodePoints(a[0], b[0]));
    return {
      keys: entries.map(([k]) => k),
      descriptions: entries.map(([, d]) => (d === null || d === undefined ? null : d)),
    };
  }
  if (question.type === "score") {
    return {
      keys: question.options.map((_, i) => String(i)),
      descriptions: question.options,
    };
  }
  throw new TypeError(`clef: unsupported question type ${question.type}`);
}

function encodeClefField(schema, q, i, encode) {
  const id = q.id ?? String(i);
  const instructions = q.instructions === null || q.instructions === undefined || q.instructions === ""
    ? String(id)
    : q.instructions;
  const { keys, descriptions } = clefQuestionOptions(q);
  schema.push(...encode(`\nFIELD ${i + 1}\nID: ${id}\nTYPE: ${q.type}\nINSTRUCTION: `));
  const qStart = schema.length;
  schema.push(...encode(renderClefContent(instructions)));
  const qEnd = schema.length;
  schema.push(...encode("\nALLOWED OPTIONS:\n"));
  const optionSpans = [];
  keys.forEach((key, j) => {
    schema.push(...encode(`OPTION ${j + 1}: `));
    const oStart = schema.length;
    const semantics = { option_id: key };
    const d = descriptions[j];
    if (d !== null && d !== undefined) semantics.description = d;
    schema.push(...encode(renderClefContent(semantics)));
    optionSpans.push([oStart, schema.length]);
    schema.push(...encode("\n"));
  });
  schema.push(...encode("END FIELD\n"));
  return {
    id: String(id),
    type: CLEF_QTYPE[q.type],
    instructions,
    optionIds: keys,
    questionSpan: [qStart, qEnd],
    optionSpans,
  };
}

export function encodeClefRecord({
  encode,
  stateText,
  questions,
  maxLength = CLEF_DEFAULT_MAX_LEN,
  maxStateTokens = null,
}) {
  const schema = [];
  const encoded = questions.map((q, i) => encodeClefField(schema, q, i, encode));
  if (encoded.length === 0) throw new TypeError("clef: the record has no questions");

  const shortState = "\n\nSCHEMA FIELDS:\n";
  const prefix = encode(CLEF_PREFIX(CLEF_SYSTEM_PROMPT));
  const suffix = encode(CLEF_SUFFIX);
  const schemaHead = encode(shortState);
  const prefixSchema = [...schemaHead, ...schema];

  let stateIds = encode(renderClefContent(stateText ?? ""));
  const fullStateLength = stateIds.length;
  if (maxStateTokens !== null && maxStateTokens !== undefined) {
    stateIds = stateIds.slice(0, maxStateTokens);
  }
  const fixedLength = prefix.length + prefixSchema.length + suffix.length;
  if (fixedLength > maxLength) {
    throw new RangeError(
      `clef: schema requires ${fixedLength} tokens before the state; maximum is ${maxLength}`);
  }
  stateIds = stateIds.slice(0, maxLength - fixedLength);

  const offset = prefix.length + stateIds.length + schemaHead.length;
  const ids = [...prefix, ...stateIds, ...prefixSchema, ...suffix];
  return {
    ids,
    questions: encoded.map((q) => ({
      ...q,
      questionSpan: [q.questionSpan[0] + offset, q.questionSpan[1] + offset],
      optionSpans: q.optionSpans.map(([a, e]) => [a + offset, e + offset]),
    })),
    length: ids.length,
    truncated: stateIds.length < fullStateLength,
  };
}

export function packClefBatch(record) {
  const Q = record.questions.length;
  const K = Math.max(...record.questions.map((q) => q.optionIds.length));
  const S = Q * K;
  const L = record.ids.length;
  const poolGlobal = new Float32Array(L);
  const poolQuestion = new Float32Array(Q * L);
  const poolOption = new Float32Array(S * L);
  const slotQuestion = new Array(S);
  const typeIds = new Array(Q);
  const optMask = new Uint8Array(S);
  const counts = new Array(Q);
  const setSpan = (view, row, [a, e]) => {
    if (e <= a) return;
    const w = 1 / (e - a);
    for (let t = a; t < e; t++) view[row * L + t] = w;
  };
  poolGlobal[L - 1] = 1;
  for (let q = 0; q < Q; q++) {
    const item = record.questions[q];
    typeIds[q] = item.type;
    counts[q] = item.optionIds.length;
    setSpan(poolQuestion, q, item.questionSpan);
    for (let k = 0; k < K; k++) {
      const s = q * K + k;
      slotQuestion[s] = q;
      if (k >= item.optionSpans.length) continue;
      setSpan(poolOption, s, item.optionSpans[k]);
      optMask[s] = 1;
    }
  }
  return {
    Q, K, S, L,
    poolGlobal, poolQuestion, poolOption,
    slotQuestion, typeIds, optMask, counts,
  };
}

function clefChoiceAnswer(q, p) {
  const { keys } = clefQuestionOptions(q);
  const best = argmax(p);
  const choice = keys[best];
  const index = q.options.indexOf(choice);
  return {
    type: "choice",
    choice,
    index: index === -1 ? best : index,
    probabilities: Object.fromEntries(
      q.options.map((label) => [label, p[keys.indexOf(String(label))]])),
    confidence: Math.max(...p),
  };
}

function clefNoulAnswer(q, p) {
  const pTrue = p[0];
  const pFalse = p[1];
  const [noLabel, yesLabel] = q.options;
  return {
    type: "noul",
    noul: pTrue,
    probabilities: { [noLabel]: pFalse, [yesLabel]: pTrue },
    confidence: Math.max(pTrue, pFalse),
  };
}

function clefScoreAnswer(q, p) {
  const values = q.options.map((_, j) => j);
  return {
    type: "score",
    score: p.reduce((acc, pj, j) => acc + pj * values[j], 0),
    level: argmax(p),
    legend: Object.fromEntries(q.options.map((level, j) => [String(j), level])),
    probabilities: Object.fromEntries(p.map((pj, j) => [String(j), pj])),
    confidence: Math.max(...p),
  };
}

export function clefAnswers({ probs, questions }) {
  return questions.map((q, i) => {
    const p = probs[i];
    if (q.type === "choice") return clefChoiceAnswer(q, p);
    if (q.type === "noul") return clefNoulAnswer(q, p);
    return clefScoreAnswer(q, p);
  });
}
