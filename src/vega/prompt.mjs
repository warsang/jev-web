import { VEGA_DEFAULTS } from "./constants.mjs";

const VEGA_HEAD = "Observation:\n";
const VEGA_QUESTION = "\n\nMeasurement ({t}): {ins}\nPossible outcomes:";
const VEGA_OPTION = "\n* {o}";
const VEGA_END = "\nOutcome:";
const VEGA_QUERY_FIRST = "Question to keep in mind while reading ({t}): {ins}\n\n";

export function vegaQuestionDef(question) {
  const ins = typeof question.instructions === "string"
    ? question.instructions
    : vegaJsonDumps(question.instructions, true);
  if (question.type === "noul") {
    return { t: "boolean", ins, crit: { ...(question.criteria ?? {}) } };
  }
  if (question.type === "score") {
    return { t: "score", ins, crit: [...question.options] };
  }
  const crit = question.criteria && typeof question.criteria === "object"
    && !Array.isArray(question.criteria)
    ? question.criteria
    : Object.fromEntries(question.options.map((o) => [String(o), null]));
  return { t: "choice", ins, crit };
}

export function vegaJsonDumps(value, ensureAscii = false) {
  const esc = (s) => {
    let out = '"';
    for (const ch of s) {
      const c = ch.codePointAt(0);
      if (ch === '"') out += '\\"';
      else if (ch === "\\") out += "\\\\";
      else if (ch === "\n") out += "\\n";
      else if (ch === "\r") out += "\\r";
      else if (ch === "\t") out += "\\t";
      else if (c < 0x20) out += "\\u" + c.toString(16).padStart(4, "0");
      else if (ensureAscii && c > 0x7f) {
        if (c > 0xffff) {
          const u = c - 0x10000;
          out += "\\u" + (0xd800 + (u >> 10)).toString(16).padStart(4, "0");
          out += "\\u" + (0xdc00 + (u & 0x3ff)).toString(16).padStart(4, "0");
        } else out += "\\u" + c.toString(16).padStart(4, "0");
      } else out += ch;
    }
    return out + '"';
  };
  const go = (x) => {
    if (x === null || x === undefined) return "null";
    if (typeof x === "string") return esc(x);
    if (typeof x === "boolean") return x ? "true" : "false";
    if (typeof x === "number") return String(x);
    if (Array.isArray(x)) return "[" + x.map(go).join(", ") + "]";
    return "{" + Object.entries(x).map(([k, v]) => esc(k) + ": " + go(v)).join(", ") + "}";
  };
  return go(value);
}

function vegaCritText(v) {
  return typeof v === "string" ? v : vegaJsonDumps(v, false);
}

export function renderVegaText(content) {
  return typeof content === "string" ? content : vegaJsonDumps(content, false);
}

export function vegaOptionTexts(qdef) {
  if (qdef.t === "choice") {
    return Object.entries(qdef.crit).map(([k, v]) => {
      const d = v === null || v === undefined ? "" : vegaCritText(v);
      return d ? `${k} - ${d}` : String(k);
    });
  }
  if (qdef.t === "score") {
    return qdef.crit.map((c, i) => `level ${i} - ${vegaCritText(c)}`);
  }
  const crit = qdef.crit ?? {};
  const no = crit.false === null || crit.false === undefined ? "" : vegaCritText(crit.false);
  const yes = crit.true === null || crit.true === undefined ? "" : vegaCritText(crit.true);
  return [
    `no - ${no || "the statement does not hold"}`,
    `yes - ${yes || "the statement holds"}`,
  ];
}

function fitVegaFixed({
  encode, qdef, options, bos, maxLen, optMaxTokens, insMaxTokens,
}) {
  let truncated = false;
  const enc = (s) => encode(s, false);
  const head = enc(VEGA_HEAD);
  const qFull = enc(VEGA_QUESTION.replace("{t}", qdef.t).replace("{ins}", qdef.ins));
  if (qFull.length > insMaxTokens) truncated = true;
  let qids = qFull.slice(0, insMaxTokens);
  let oids = options.map((o) => {
    const full = enc(VEGA_OPTION.replace("{o}", o));
    if (full.length > optMaxTokens) truncated = true;
    return full.slice(0, optMaxTokens);
  });
  const end = enc(VEGA_END);
  let fixed = bos.length + head.length + qids.length
    + oids.reduce((n, o) => n + o.length, 0) + end.length;
  if (fixed > maxLen - 16) {
    const per = Math.max(3, Math.floor(
      (maxLen - 16 - bos.length - head.length - end.length - Math.min(qids.length, 64))
      / Math.max(1, oids.length)));
    oids = oids.map((o) => {
      if (o.length > per) truncated = true;
      return o.slice(0, per);
    });
    const qRoom = Math.max(
      8, maxLen - 16 - bos.length - head.length - end.length
        - oids.reduce((n, o) => n + o.length, 0));
    if (qids.length > qRoom) truncated = true;
    qids = qids.slice(0, qRoom);
    fixed = bos.length + head.length + qids.length
      + oids.reduce((n, o) => n + o.length, 0) + end.length;
  }
  return { head, qids, oids, end, fixed, truncated };
}

function fitVegaState({
  encode, qdef, stateText, fixed, maxLen, insMaxTokens,
  queryFirstMaxState, truncateState,
}) {
  let truncated = false;
  const st = encode(stateText, false);
  let pre = [];
  if (queryFirstMaxState && st.length < queryFirstMaxState) {
    const preFull = encode(
      VEGA_QUERY_FIRST.replace("{t}", qdef.t).replace("{ins}", qdef.ins), false);
    const cap = Math.min(128, insMaxTokens);
    if (preFull.length > cap) truncated = true;
    pre = preFull.slice(0, cap);
    fixed += pre.length;
  }
  const room = Math.max(0, maxLen - fixed);
  if (!truncateState && st.length > room) {
    throw new RangeError(
      `vega: state is ${st.length} tokens, only ${room} fit in maxLen=${maxLen}`
      + " (this export refuses a truncated state; raise maxLen)");
  }
  if (st.length > room) truncated = true;
  return { st: st.slice(0, room), pre, truncated };
}

function assembleVegaPrompt({ bos, pre, head, st, qids, oids, end }) {
  const ids = [...bos, ...pre, ...head];
  const s0 = ids.length;
  ids.push(...st);
  const spans = { state: st.length ? [s0, ids.length] : [bos.length, s0] };
  const q0 = ids.length;
  ids.push(...qids);
  spans.question = [q0, ids.length];
  spans.options = [];
  for (const o of oids) {
    const a = ids.length;
    ids.push(...o);
    spans.options.push([a, ids.length]);
  }
  ids.push(...end);
  spans.last = ids.length - 1;
  return { ids, spans };
}

export function buildVegaPrompt({
  encode,
  stateText,
  qdef,
  maxLen,
  bosId = null,
  queryFirstMaxState = VEGA_DEFAULTS.queryFirstMaxState,
  optMaxTokens = VEGA_DEFAULTS.optMaxTokens,
  insMaxTokens = VEGA_DEFAULTS.insMaxTokens,
  truncateState = true,
}) {
  const options = vegaOptionTexts(qdef);
  const bos = bosId === null ? [] : [bosId];
  const fixed = fitVegaFixed({
    encode, qdef, options, bos, maxLen, optMaxTokens, insMaxTokens,
  });
  const state = fitVegaState({
    encode, qdef, stateText, fixed: fixed.fixed, maxLen, insMaxTokens,
    queryFirstMaxState, truncateState,
  });
  return {
    ...assembleVegaPrompt({
      bos, pre: state.pre, head: fixed.head, st: state.st,
      qids: fixed.qids, oids: fixed.oids, end: fixed.end,
    }),
    truncated: fixed.truncated || state.truncated,
  };
}

