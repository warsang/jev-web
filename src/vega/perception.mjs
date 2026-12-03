import { VEGA_DEFAULTS } from "./constants.mjs";

export function vegaRoute(gates, threshold = 0.5) {
  if (!gates?.length) return -1;
  let best = 0;
  for (let i = 1; i < gates.length; i++) if (gates[i] > gates[best]) best = i;
  return gates[best] >= threshold ? best : -1;
}

export function vegaTextPositions(L) {
  const out = new BigInt64Array(3 * L);
  for (let i = 0; i < L; i++) {
    out[i] = BigInt(i);
    out[L + i] = BigInt(i);
    out[2 * L + i] = BigInt(i);
  }
  return out;
}

export function emptyVegaPast(session, Tensor) {
  const feeds = {};
  for (const m of session?.inputMetadata ?? []) {
    if (m?.isTensor === false || !String(m.name).startsWith("past_")) continue;
    const dims = (m.shape ?? []).map(
      (d) => (typeof d === "number" ? d : d === "batch_size" ? 1 : 0));
    feeds[m.name] = new Tensor("float32",
      new Float32Array(dims.reduce((a, b) => a * b, 1)), dims);
  }
  return feeds;
}

function poolHiddenMean(h, a, e, out, off, d) {
  if (e <= a) return;
  for (let t = a; t < e; t++) {
    for (let j = 0; j < d; j++) out[off + j] += h[t * d + j];
  }
  for (let j = 0; j < d; j++) out[off + j] /= e - a;
}

function poolVegaChunks({ h19, spans, d, C, chunkMinTokens, chunkTokens }) {
  const chunks = new Float32Array(C * d);
  const cmask = new Uint8Array(C);
  const [s0, s1] = spans.state;
  const m = s1 - s0;
  if (m >= Math.max(chunkMinTokens, 2)) {
    const k = Math.max(2, Math.min(C, Math.floor(m / Math.max(1, chunkTokens))));
    for (let c = 0; c < k; c++) {
      const a = s0 + Math.ceil((c * m) / k);
      const e = s0 + (c === k - 1 ? m : Math.ceil(((c + 1) * m) / k));
      poolHiddenMean(h19, a, e, chunks, c * d, d);
    }
    cmask.fill(1, 0, k);
  }
  return { chunks, cmask };
}

export function poolVegaHidden({
  h13, h19, spans, d,
  chunks: C = VEGA_DEFAULTS.memoryChunks,
  chunkMinTokens = VEGA_DEFAULTS.memoryMinTokens,
  chunkTokens = VEGA_DEFAULTS.memoryChunkTokens,
  withChunks = true,
}) {
  const L = Math.floor(h13.length / d);
  const feats = new Float32Array(2 * 3 * d);
  [h13, h19].forEach((h, l) => {
    poolHiddenMean(h, spans.state[0], spans.state[1], feats, (l * 3 + 0) * d, d);
    poolHiddenMean(h, spans.question[0], spans.question[1], feats, (l * 3 + 1) * d, d);
    feats.set(h.subarray((L - 1) * d, L * d), (l * 3 + 2) * d);
  });
  const opts = new Float32Array(spans.options.length * d);
  spans.options.forEach(([a, e], k) => poolHiddenMean(h19, a, e, opts, k * d, d));
  const { chunks, cmask } = withChunks
    ? poolVegaChunks({ h19, spans, d, C, chunkMinTokens, chunkTokens })
    : { chunks: new Float32Array(C * d), cmask: new Uint8Array(C) };
  return { feats, opts, chunks, cmask };
}
