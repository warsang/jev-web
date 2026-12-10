import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchOnnxExternalData,
} from "../fetch.mjs";
import {
  JULIA_DEFAULT_FILE, JULIA_DEFAULT_MODEL, JULIA_DEFAULT_REVISION, JULIA_DEFAULTS,
} from "./constants.mjs";
import {
  bufferJuliaBatch, encodeJuliaQuestions, juliaAnswersFromLogits,
} from "./protocol.mjs";

function juliaTokenId(tok, value, name) {
  if (!Number.isInteger(value) || value < 0) {
    throw new Error(`julia: tokenizer has no ${name} token`);
  }
  return value;
}

function juliaShapeText(dims) {
  return Array.isArray(dims) ? dims.join(",") : String(dims);
}

async function openJuliaSession({
  createSession, url, executionProviders, resolvedDevice, onProgress,
}) {
  try {
    const session = await createSession(url, {
      executionProviders, graphOptimizationLevel: "all",
    });
    return { session, activeDevice: resolvedDevice };
  } catch (e) {
    if (resolvedDevice !== "webgpu") throw e;
    onProgress?.({ phase: `webgpu unavailable (${e?.message ?? e}) — retrying on wasm` });
    const session = await createSession(url, {
      executionProviders: ["wasm"], graphOptimizationLevel: "all",
    });
    return { session, activeDevice: "wasm" };
  }
}

async function openJuliaRuntime(opts = {}) {
  const {
    model = JULIA_DEFAULT_MODEL,
    revision = JULIA_DEFAULT_REVISION,
    file = JULIA_DEFAULT_FILE,
    ort = null,
    transformers = null,
    fetchImpl = fetch,
    wasmPaths = null,
    device = "auto",
    sessionFactory = null,
    onProgress = null,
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
  const effMaxLen = Number.isFinite(maxLen) && maxLen > 0 ? maxLen : JULIA_DEFAULTS.maxLen;
  if (JULIA_DEFAULTS.headLength + 4 >= effMaxLen) {
    throw new RangeError("julia: headLength leaves no context");
  }

  const tok = await tf.AutoTokenizer.from_pretrained(model, {
    revision,
    progress_callback: () => {},
  });
  const encode = (text) =>
    Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);
  const markerToken = typeof tok.mask_token === "string"
    ? tok.mask_token
    : JULIA_DEFAULTS.markerToken;
  const markerId = juliaTokenId(tok, tok.mask_token_id, "mask");
  const clsId = juliaTokenId(tok, tok.cls_token_id ?? tok.bos_token_id, "cls/bos");
  const sepId = juliaTokenId(tok, tok.sep_token_id, "sep");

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
  const { session, activeDevice } = await openJuliaSession({
    createSession,
    url: hfUrl(model, revision, file),
    executionProviders,
    resolvedDevice,
    onProgress,
  });

  return {
    ortMod, session, encode, tok, markerToken, markerId, clsId, sepId, effMaxLen,
    info: {
      family: "julia",
      model,
      revision,
      device: activeDevice,
      maxLen: effMaxLen,
    },
  };
}

function juliaGraphLogits(out, batch) {
  const logits = out.logits ?? out[Object.keys(out)[0]];
  if (!logits) throw new Error("julia: the graph did not return logits");
  const dims = logits.dims;
  if (!Array.isArray(dims) || dims.length !== 2 || dims[0] !== batch.B || dims[1] !== batch.K) {
    throw new Error(
      `julia: invalid logits shape [${juliaShapeText(dims)}] for ${batch.B} questions with ${batch.K} markers`);
  }
  return logits;
}

async function runJuliaDecide(runtime, state, questions) {
  const {
    ortMod, session, encode, tok, markerToken, markerId, clsId, sepId, effMaxLen,
  } = runtime;
  const t0 = now();
  const record = encodeJuliaQuestions({
    encode,
    stateText: state,
    questions,
    maxLength: effMaxLen,
    clsId,
    sepId,
    markerId,
    markerToken,
  });
  const int64 = (arr, dims) => new ortMod.Tensor("int64", arr, dims);
  const bool = (arr, dims) => new ortMod.Tensor("bool", arr, dims);
  const logitsRows = [];
  let runMs = 0;
  for (const row of record.rows) {
    const batch = bufferJuliaBatch([row]);
    const tRun = now();
    const out = await session.run({
      input_ids: int64(batch.ids, [batch.B, batch.L]),
      attention_mask: int64(batch.attentionMask, [batch.B, batch.L]),
      marker_pos: int64(batch.markerPos, [batch.B, batch.K]),
      marker_mask: bool(batch.markerMask, [batch.B, batch.K]),
      qtype: int64(batch.qtype, [batch.B]),
    });
    runMs += now() - tRun;
    const logits = juliaGraphLogits(out, batch);
    const data = typeof logits.getData === "function" ? await logits.getData() : logits.data;
    logitsRows.push(Array.from({ length: batch.K }, (_, j) => Number(data[j])));
  }
  const answers = juliaAnswersFromLogits({ logits: logitsRows, questions });
  const promptRow = record.rows[0];
  let prompt;
  try {
    prompt = tok.decode(promptRow.ids, { skip_special_tokens: false });
  } catch {
    prompt = promptRow.ids.join(" ");
  }
  return {
    answers,
    truncated: record.truncated,
    length: record.length,
    prompts: [prompt],
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createJuliaDecider(opts = {}) {
  const runtime = await openJuliaRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runJuliaDecide(runtime, state, questions)),
    async dispose() {
      try {
        await runtime.session.release?.();
      } catch (error) {
        reportOptionalFailure(error);
      }
    },
  };
}
