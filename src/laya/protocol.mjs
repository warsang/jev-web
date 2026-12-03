import { softmaxWithTemperature } from "../answers.mjs";
import { argmax } from "../util.mjs";
import {
  LAYA_DEFAULT_HEAD_MAX_LEN, LAYA_DEFAULT_MAX_LEN, LAYA_DEFAULT_MAX_PREFIXES,
  LAYA_DEFAULT_TEMPERATURES, LAYA_DEFAULT_TEMPERATURES_BY_OPTIONS, LAYA_QTYPE,
  clampTemperature, layaTempBucket,
} from "./constants.mjs";

export function renderLayaOptions(question) {
  if (question.type === "choice") return question.options.map(String);
  if (question.type === "score") return question.options.map((c, i) => `level ${i}: ${c}`);
  const [no, yes] = question.options;
  if (no === "no" && yes === "yes") {
    return ["false: no, the statement does not hold", "true: yes, the statement holds"];
  }
  return [`false: ${no}`, `true: ${yes}`];
}

export function buildLayaSequence({
  encode,
  ids,
  state,
  question,
  maxLen = LAYA_DEFAULT_MAX_LEN,
  headMaxLen = LAYA_DEFAULT_HEAD_MAX_LEN,
  maxPrefixes = LAYA_DEFAULT_MAX_PREFIXES,
}) {
  const options = renderLayaOptions(question);
  if (options.length > maxPrefixes) {
    throw new RangeError(
      `laya: ${question.type} with ${options.length} options exceeds max_prefixes=${maxPrefixes}`);
  }
  const qtype = LAYA_QTYPE[question.type];
  if (qtype === undefined) throw new TypeError(`laya: unsupported question type ${question.type}`);

  const strip = (s) => String(s).replace(/\[MASK\]/g, " ");
  let truncated = false;
  const headTokens = encode(`${question.type} question: ${strip(question.instructions)}`);
  let optIds = options.map((o) => {
    const full = encode(` ${strip(o)}`);
    if (full.length > 48) truncated = true;
    return [ids.mask, ...full.slice(0, 48)];
  });

  let optBudget = headMaxLen - optIds.reduce((n, o) => n + o.length, 0);
  if (optBudget < 16) {
    const per = Math.max(4, Math.floor((headMaxLen - 16) / Math.max(1, optIds.length)));
    optIds = optIds.map((o) => {
      if (o.length > per) truncated = true;
      return o.slice(0, per);
    });
    optBudget = headMaxLen - optIds.reduce((n, o) => n + o.length, 0);
  }
  const headBudget = Math.max(8, optBudget);
  if (headTokens.length > headBudget) truncated = true;
  const headIds = headTokens.slice(0, headBudget);

  let seq = [ids.cls, ...headIds, ids.sep];
  const markers = [];
  for (const o of optIds) {
    markers.push(seq.length);
    seq.push(...o);
  }
  seq.push(ids.sep);
  const room = Math.max(0, maxLen - seq.length - 1);
  const stateTokens = encode(String(state ?? ""));
  const stateIds = stateTokens.slice(0, room);
  if (stateIds.length < stateTokens.length) truncated = true;
  seq = [...seq, ...stateIds, ids.sep];

  const clipped = seq.slice(0, maxLen);
  if (clipped.length < seq.length) truncated = true;
  return {
    ids: clipped,
    markers: markers.filter((m) => m < maxLen),
    qtype,
    truncated,
  };
}

export function collateLayaItems(items, padId = 0) {
  const n = items.length;
  const L = Math.max(...items.map((it) => it.ids.length));
  const M = Math.max(...items.map((it) => it.markers.length));
  const inputIds = new BigInt64Array(n * L).fill(BigInt(padId));
  const attention = new BigInt64Array(n * L);
  const markerPos = new BigInt64Array(n * M);
  const markerMask = new Uint8Array(n * M);
  const qtype = new BigInt64Array(n);
  items.forEach((it, i) => {
    it.ids.forEach((v, j) => { inputIds[i * L + j] = BigInt(v); attention[i * L + j] = 1n; });
    it.markers.forEach((m, j) => { markerPos[i * M + j] = BigInt(m); markerMask[i * M + j] = 1; });
    qtype[i] = BigInt(it.qtype);
  });
  return { n, L, M, inputIds, attention, markerPos, markerMask, qtype };
}

function layaChoiceAnswer(q, probs, confidence) {
  const best = argmax(probs);
  return {
    type: "choice",
    choice: q.options[best],
    index: best,
    probabilities: Object.fromEntries(q.options.map((o, j) => [o, probs[j]])),
    confidence,
  };
}

function layaScoreAnswer(q, probs, confidence) {
  const expected = probs.reduce((acc, p, j) => acc + p * j, 0);
  return {
    type: "score",
    score: expected,
    level: argmax(probs),
    probabilities: Object.fromEntries(q.options.map((o, j) => [o, probs[j]])),
    confidence,
  };
}

function layaNoulAnswer(q, probs) {
  const yes = probs[1];
  return {
    type: "noul",
    noul: yes,
    probabilities: { [q.options[0]]: probs[0], [q.options[1]]: probs[1] },
    confidence: Math.max(yes, 1 - yes),
  };
}

export function layaAnswersFromLogits({
  logits,
  questions,
  markerCounts,
  temperatures = LAYA_DEFAULT_TEMPERATURES,
  temperatureByOptions = LAYA_DEFAULT_TEMPERATURES_BY_OPTIONS,
}) {
  const answers = [];
  let offset = 0;
  questions.forEach((q, i) => {
    const k = markerCounts[i];
    const qtype = LAYA_QTYPE[q.type];
    const t = clampTemperature(
      temperatureByOptions[layaTempBucket(qtype, k)] ?? temperatures[qtype] ?? 1,
    );
    const probs = softmaxWithTemperature(Array.from(logits.slice(offset, offset + k), Number), t);
    offset += k;

    const entropy = k > 1
      ? -probs.reduce((acc, p) => acc + p * Math.log(Math.max(p, 1e-12)), 0) / Math.log(k)
      : 0;
    const confidence = Math.min(1, Math.max(0, 1 - entropy));

    if (q.type === "choice") answers.push(layaChoiceAnswer(q, probs, confidence));
    else if (q.type === "score") answers.push(layaScoreAnswer(q, probs, confidence));
    else answers.push(layaNoulAnswer(q, probs));
  });
  return answers;
}
