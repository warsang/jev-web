import {
  STRANDS_DEFAULT_MAX_LEN, STRANDS_MAX_QUESTION_FRACTION,
} from "./constants.mjs";
import { strandsOptionTokenIndices } from "./protocol.mjs";

function buildStrandsItem({ rq, chunkIds, encode, reserve, stateIds }) {
  const lineChunks = chunkIds.slice(1, 1 + rq.slotLabels.length);
  const lineIds = lineChunks.map((ids, i) =>
    encode(rq.chunks[1 + i].slice(0, -1), false));
  const inChunk = strandsOptionTokenIndices(lineIds, lineChunks);

  let ids = chunkIds.flat();
  let optIdx = inChunk.map((p, i) => {
    let off = 0;
    for (let c = 0; c < 1 + i; c++) off += chunkIds[c].length;
    return off + p;
  });
  let truncated = false;
  if (ids.length > reserve) {
    const cut = ids.length - reserve;
    ids = ids.slice(cut);
    truncated = true;
    optIdx = optIdx.map((p) => p - cut);
    if (optIdx.some((p) => p < 0)) {
      throw new RangeError(
        "strands: the prompt was truncated through its option list; shorten the instructions");
    }
  }
  const full = [...stateIds, ...ids];
  return {
    truncated,
    item: {
      ids: full,
      optIdx: optIdx.map((p) => p + stateIds.length),
      kind: rq.kind,
    },
  };
}

export function buildStrandsBatch({
  encode,
  stateText,
  rendered,
  maxLen = STRANDS_DEFAULT_MAX_LEN,
  maxQuestionFraction = STRANDS_MAX_QUESTION_FRACTION,
}) {
  const questionChunks = rendered.map((rq) => ({
    rq,
    chunkIds: rq.chunks.map((c) => encode(c, false)),
  }));
  const longest = Math.max(...questionChunks.map((q) => q.chunkIds.flat().length));
  const reserve = Math.min(longest, Math.max(1, Math.floor(maxLen * maxQuestionFraction)));
  const stateBudget = Math.max(1, maxLen - reserve);
  let stateIds = encode(stateText, true);
  let truncated = false;
  if (stateIds.length > stateBudget) {
    stateIds = stateIds.slice(0, stateBudget);
    truncated = true;
  }

  const items = questionChunks.map(({ rq, chunkIds }) => {
    const built = buildStrandsItem({ rq, chunkIds, encode, reserve, stateIds });
    if (built.truncated) truncated = true;
    return built.item;
  });
  return { items, truncated };
}

export function collateStrandsItems(items) {
  const n = items.length;
  const L = Math.max(...items.map((it) => it.ids.length));
  const K = Math.max(...items.map((it) => it.optIdx.length));
  const inputIds = new BigInt64Array(n * L);
  const attention = new BigInt64Array(n * L);
  const optionPos = new BigInt64Array(n * K);
  const answerPos = new BigInt64Array(n);
  items.forEach((it, i) => {
    it.ids.forEach((v, j) => { inputIds[i * L + j] = BigInt(v); attention[i * L + j] = 1n; });
    it.optIdx.forEach((p, j) => { optionPos[i * K + j] = BigInt(Math.max(0, p)); });
    answerPos[i] = BigInt(it.ids.length - 1);
  });
  return { n, L, K, inputIds, attention, optionPos, answerPos };
}
