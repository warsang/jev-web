import { VEGA_DEFAULTS } from "./constants.mjs";

export function packVegaBatch(items, { padId = 0, chunks: C = VEGA_DEFAULTS.memoryChunks } = {}) {
  const n = items.length;
  const L = Math.max(...items.map((it) => it.ids.length));
  const K = Math.max(...items.map((it) => it.options.length));
  const nseg = 3 + K;
  const rows = nseg + C;
  const inputIds = new BigInt64Array(n * L);
  const attention = new BigInt64Array(n * L);
  const pool = new Float32Array(n * rows * L);
  const optMask = new Uint8Array(n * K);
  const qtypes = [];
  items.forEach((it, b) => {
    it.ids.forEach((v, j) => {
      inputIds[b * L + j] = BigInt(v);
      attention[b * L + j] = 1n;
    });
    const setSpan = (row, [a, e]) => {
      const len = Math.max(1, e - a);
      for (let t = a; t < e; t++) pool[(b * rows + row) * L + t] = 1 / len;
    };
    setSpan(0, it.spans.state);
    setSpan(1, it.spans.question);
    it.spans.options.forEach((span, k) => {
      if (k >= K) return;
      setSpan(3 + k, span);
      optMask[b * K + k] = 1;
    });
    pool[(b * rows + 2) * L + it.spans.last] = 1;
    qtypes.push(it.qtype);
  });
  return {
    inputIds, attention, pool, poolDims: [n, rows, L],
    n, L, K, qtypes, optMask, nseg,
  };
}

export function packVegaChunks(pool, items, L, {
  chunks: C = VEGA_DEFAULTS.memoryChunks,
  chunkMinTokens = VEGA_DEFAULTS.memoryMinTokens,
  chunkTokens = VEGA_DEFAULTS.memoryChunkTokens,
  nseg = 3 + Math.max(...items.map((it) => it.options.length)),
} = {}) {
  const n = items.length;
  const chunkMask = new Uint8Array(n * C);
  items.forEach((it, b) => {
    const [s0, s1] = it.spans.state;
    const len = s1 - s0;
    if (len < Math.max(chunkMinTokens, 2)) return;
    const k = Math.max(2, Math.min(C, Math.floor(len / Math.max(1, chunkTokens))));
    for (let c = 0; c < k; c++) {
      const row = b * (nseg + C) + nseg + c;
      let count = 0;
      for (let t = s0; t < s1; t++) {
        if (Math.floor(((t - s0) * k) / len) === c) { pool[row * L + t] = 1; count++; }
      }
      if (count > 0) {
        for (let t = s0; t < s1; t++) {
          if (pool[row * L + t]) pool[row * L + t] = 1 / count;
        }
        chunkMask[b * C + c] = 1;
      }
    }
  });
  return chunkMask;
}
