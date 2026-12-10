import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchCachedJson, fetchOnnxExternalData,
} from "../fetch.mjs";
import {
  D1OMNI_BOS, D1OMNI_DEFAULT_FILE, D1OMNI_DEFAULT_MODEL, D1OMNI_DEFAULT_REVISION,
  D1OMNI_DEFAULTS, D1OMNI_MARKER, D1OMNI_PAD, D1OMNI_RESERVED,
} from "./constants.mjs";
import {
  buildD1OmniPrompt, d1OmniAnswersFromLogits,
} from "./protocol.mjs";

async function loadD1OmniConfig(url, fetchImpl) {
  try {
    return await fetchCachedJson(url, { fetchImpl, nullOn404: true });
  } catch (error) {
    reportOptionalFailure(error);
    return null;
  }
}

function positiveInteger(value, fallback) {
  return Number.isInteger(value) && value > 0 ? value : fallback;
}

function d1OmniTokenId(tok, token) {
  const id = tok.convert_tokens_to_ids?.(token);
  if (!Number.isInteger(id) || id < 0) {
    throw new Error(`d1-omni: tokenizer has no ${token} token`);
  }
  return id;
}

async function openD1OmniSession({
  createSession, url, executionProviders, resolvedDevice, onProgress,
}) {
  try {
    return {
      session: await createSession(url, {
        executionProviders, graphOptimizationLevel: "all",
      }),
      activeDevice: resolvedDevice,
    };
  } catch (e) {
    if (resolvedDevice !== "webgpu") throw e;
    onProgress?.({ phase: `webgpu unavailable (${e?.message ?? e}) — retrying on wasm` });
    const session = await createSession(url, {
      executionProviders: ["wasm"], graphOptimizationLevel: "all",
    });
    return { session, activeDevice: "wasm" };
  }
}

async function openD1OmniRuntime(opts = {}) {
  const {
    model = D1OMNI_DEFAULT_MODEL,
    revision = D1OMNI_DEFAULT_REVISION,
    file = D1OMNI_DEFAULT_FILE,
    ort = null,
    transformers = null,
    fetchImpl = fetch,
    wasmPaths = null,
    device = "auto",
    sessionFactory = null,
    onProgress = null,
    batchSize = D1OMNI_DEFAULTS.batchSize,
    maxLen = null,
    scope = globalThis,
  } = opts;
  const builtinOrt = ort == null;
  const nodeRuntime = typeof process !== "undefined" && process.versions?.node != null;
  const ortMod = ort ?? (nodeRuntime
    ? await import("onnxruntime-web")
    : await import("onnxruntime-web/wasm"));
  const tf = transformers ?? (await import("@huggingface/transformers"));
  if (wasmPaths) {
    try {
      ortMod.env.wasm.wasmPaths = wasmPaths;
    } catch (error) {
      reportOptionalFailure(error);
    }
  }
  const resolvedDevice = builtinOrt
    ? "wasm"
    : device !== "auto"
      ? device
      : (scope?.navigator?.gpu ? "webgpu" : "wasm");
  const executionProviders = resolvedDevice === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];

  const configUrl = hfUrl(model, revision, "config.json");
  const config = await loadD1OmniConfig(configUrl, fetchImpl);
  const configSource = config === null ? null : configUrl;
  const effMaxLen = Number.isFinite(maxLen) && maxLen > 0 ? maxLen : D1OMNI_DEFAULTS.maxLen;
  const effBatchSize = positiveInteger(batchSize, D1OMNI_DEFAULTS.batchSize);

  const tok = await tf.AutoTokenizer.from_pretrained(model, {
    revision,
    progress_callback: () => {},
  });
  const encode = (text) =>
    Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);
  const tokenId = (token) => d1OmniTokenId(tok, token);
  for (const token of [...Object.values(D1OMNI_RESERVED), D1OMNI_MARKER]) tokenId(token);
  const bosId = Number.isInteger(tok.bos_token_id) ? tok.bos_token_id : tokenId(D1OMNI_BOS);
  const padId = Number.isInteger(tok.pad_token_id) ? tok.pad_token_id : tokenId(D1OMNI_PAD);

  const createSession = sessionFactory
    ?? (async (u, sessionOpts) => {
      const report = (progress) => onProgress?.(progress);
      const bytes = await fetchCachedBytes(u, {
        fetchImpl, onProgress: report, persist: true,
      });
      const external = await fetchOnnxExternalData(u, { fetchImpl, onProgress: report });
      const options = external ? { ...sessionOpts, externalData: [external] } : sessionOpts;
      return ortMod.InferenceSession.create(bytes, options);
    });
  const { session, activeDevice } = await openD1OmniSession({
    createSession,
    url: hfUrl(model, revision, file),
    executionProviders,
    resolvedDevice,
    onProgress,
  });

  const info = {
    family: "d1-omni",
    model,
    revision,
    file,
    device: activeDevice,
    maxLen: effMaxLen,
    configSource,
  };
  return {
    ortMod, session, encode, tokenId, bosId, padId, tok, info, effMaxLen, effBatchSize,
  };
}

function packD1OmniBatch(rows, padId) {
  const B = rows.length;
  const L = Math.max(...rows.map((row) => row.ids.length));
  const K = Math.max(...rows.map((row) => row.markers.length));
  const inputIds = new BigInt64Array(B * L).fill(BigInt(padId));
  const attentionMask = new BigInt64Array(B * L);
  const markerPos = new BigInt64Array(B * K);
  const markerMask = new BigInt64Array(B * K);
  const qtype = new BigInt64Array(B);
  rows.forEach((row, i) => {
    row.ids.forEach((id, t) => {
      inputIds[i * L + t] = BigInt(id);
      attentionMask[i * L + t] = 1n;
    });
    row.markers.forEach((position, j) => {
      markerPos[i * K + j] = BigInt(position);
      markerMask[i * K + j] = 1n;
    });
    qtype[i] = BigInt(row.qtype);
  });
  return { B, L, K, inputIds, attentionMask, markerPos, markerMask, qtype };
}

function d1OmniShapeText(dims) {
  return Array.isArray(dims) ? dims.join(",") : String(dims);
}

function d1OmniGraphLogits(out, batch) {
  const logits = out.logits ?? out[Object.keys(out)[0]];
  if (!logits) throw new Error("d1-omni: the graph did not return logits");
  const dims = logits.dims;
  if (!Array.isArray(dims) || dims.length !== 2 || dims[0] !== batch.B || dims[1] !== batch.K) {
    throw new Error(
      `d1-omni: invalid logits shape [${d1OmniShapeText(dims)}] for ${batch.B} questions with ${batch.K} marker slots`);
  }
  return logits;
}

function d1OmniDecode(tok, ids) {
  try {
    return tok.decode(ids, { skip_special_tokens: false });
  } catch {
    return ids.join(" ");
  }
}

async function runD1OmniDecide(runtime, state, questions) {
  const {
    ortMod, session, encode, tokenId, bosId, padId, tok, effMaxLen, effBatchSize,
  } = runtime;
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const rows = normalized.map((question) => buildD1OmniPrompt({
    encode, tokenId, bosId, state: state ?? null, question, maxLen: effMaxLen,
  }));
  const int64 = (data, dims) => new ortMod.Tensor("int64", data, dims);
  const logitsRows = [];
  let runMs = 0;
  for (let start = 0; start < rows.length; start += effBatchSize) {
    const batch = packD1OmniBatch(rows.slice(start, start + effBatchSize), padId);
    const tRun = now();
    const out = await session.run({
      input_ids: int64(batch.inputIds, [batch.B, batch.L]),
      attention_mask: int64(batch.attentionMask, [batch.B, batch.L]),
      prefix_len: int64(new BigInt64Array(batch.B), [batch.B]),
      marker_pos: int64(batch.markerPos, [batch.B, batch.K]),
      marker_mask: int64(batch.markerMask, [batch.B, batch.K]),
      qtype: int64(batch.qtype, [batch.B]),
    });
    runMs += now() - tRun;
    const logits = d1OmniGraphLogits(out, batch);
    for (let i = 0; i < batch.B; i++) {
      const count = rows[start + i].markers.length;
      logitsRows.push(Array.from(
        { length: count },
        (_, j) => Number(logits.data[i * batch.K + j])));
    }
  }
  return {
    answers: d1OmniAnswersFromLogits({ logits: logitsRows, questions: normalized }),
    truncated: false,
    length: Math.max(...rows.map((row) => row.ids.length)),
    prompts: rows.map((row) => d1OmniDecode(tok, row.ids)),
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createD1OmniDecider(opts = {}) {
  const runtime = await openD1OmniRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runD1OmniDecide(runtime, state, questions)),
    async dispose() {
      try {
        await runtime.session.release?.();
      } catch (error) {
        reportOptionalFailure(error);
      }
    },
  };
}
