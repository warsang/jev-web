import { normalizeQuestions } from "../questions.mjs";
import { softmaxWithTemperature } from "../answers.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchCachedJson, fetchOnnxExternalData,
} from "../fetch.mjs";
import {
  CLEF_DEFAULT_FILE, CLEF_DEFAULT_MODEL, CLEF_DEFAULT_REVISION, CLEF_DEFAULTS,
} from "./constants.mjs";
import {
  clefAnswers, encodeClefRecord, packClefBatch, renderClefContent,
} from "./protocol.mjs";

async function loadClefConfig(url, fetchImpl) {
  try {
    return await fetchCachedJson(url, { fetchImpl, nullOn404: true });
  } catch (error) {
    reportOptionalFailure(error);
    return null;
  }
}

async function openClefSession({
  createSession, url, executionProviders, resolvedDevice, onProgress,
}) {
  try {
    return await createSession(url, {
      executionProviders, graphOptimizationLevel: "all",
    });
  } catch (e) {
    if (resolvedDevice !== "webgpu") throw e;
    onProgress?.({ phase: `webgpu unavailable (${e?.message ?? e}) — retrying on wasm` });
    return createSession(url, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  }
}

async function openClefRuntime(opts = {}) {
  const {
    model = CLEF_DEFAULT_MODEL,
    revision = CLEF_DEFAULT_REVISION,
    file = CLEF_DEFAULT_FILE,
    tokenizerModel = null,
    tokenizerRevision = null,
    configUrl = null,
    ort = null,
    transformers = null,
    fetchImpl = fetch,
    wasmPaths = null,
    device = "auto",
    sessionFactory = null,
    onProgress = null,
    maxLen = null,
    maxStateTokens = CLEF_DEFAULTS.maxStateTokens,
    scope = globalThis,
  } = opts;
  const ortMod = ort ?? (await import("onnxruntime-web"));
  const tf = transformers ?? (await import("@huggingface/transformers"));
  if (wasmPaths) {
    try { ortMod.env.wasm.wasmPaths = wasmPaths; } catch (error) { reportOptionalFailure(error); }
  }
  const resolvedDevice = device !== "auto"
    ? device
    : (scope?.navigator?.gpu ? "webgpu" : "wasm");
  const executionProviders = resolvedDevice === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];

  const url = configUrl ?? hfUrl(model, revision, "clef_config.json");
  const config = await loadClefConfig(url, fetchImpl);
  const configSource = config != null ? url : null;
  const cfg = { ...CLEF_DEFAULTS, ...(config ?? {}) };
  const effMaxLen = Number.isFinite(maxLen) && maxLen > 0 ? maxLen : cfg.maxLen;

  const tok = await tf.AutoTokenizer.from_pretrained(tokenizerModel ?? model, {
    revision: tokenizerRevision ?? (tokenizerModel ? "main" : revision),
    progress_callback: () => {},
  });
  const encode = (text) =>
    Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);

  const createSession = sessionFactory
    ?? (async (u, sessionOpts) => {
      const bytes = await fetchCachedBytes(u, {
        fetchImpl, onProgress: (p) => onProgress?.(p), persist: true,
      });
      const external = await fetchOnnxExternalData(u, { fetchImpl });
      const options = external ? { ...sessionOpts, externalData: [external] } : sessionOpts;
      return ortMod.InferenceSession.create(bytes, options);
    });
  const session = await openClefSession({
    createSession, url: hfUrl(model, revision, file),
    executionProviders, resolvedDevice, onProgress,
  });

  const info = {
    family: "clef",
    model,
    revision,
    device: resolvedDevice,
    maxLen: effMaxLen,
    maxStateTokens: maxStateTokens ?? cfg.max_state_tokens ?? null,
    head: config?.head ?? null,
    configSource,
  };
  return {
    ortMod, session, encode, tok, info, cfg, effMaxLen, maxStateTokens,
  };
}

async function runClefDecide(runtime, state, questions) {
  const {
    ortMod, session, encode, tok, cfg, effMaxLen, maxStateTokens,
  } = runtime;
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const stateText = renderClefContent(state ?? "");
  const record = encodeClefRecord({
    encode, stateText, questions: normalized,
    maxLength: effMaxLen,
    maxStateTokens: maxStateTokens ?? cfg.max_state_tokens ?? null,
  });
  const batch = packClefBatch(record);

  const int64 = (arr, dims) => new ortMod.Tensor("int64", BigInt64Array.from(arr, BigInt), dims);
  const f32 = (arr, dims) => new ortMod.Tensor("float32", arr, dims);
  const bool = (arr, dims) => new ortMod.Tensor("bool", Uint8Array.from(arr), dims);
  const tRun = now();
  const out = await session.run({
    input_ids: int64(record.ids, [1, batch.L]),
    attention_mask: int64(record.ids.map(() => 1), [1, batch.L]),
    pool_global: f32(batch.poolGlobal, [1, 1, batch.L]),
    pool_question: f32(batch.poolQuestion, [1, batch.Q, batch.L]),
    pool_option: f32(batch.poolOption, [1, batch.S, batch.L]),
    type_ids: int64(batch.typeIds, [batch.Q]),
    slot_question: int64(batch.slotQuestion, [batch.S]),
    opt_mask: bool(batch.optMask, [batch.S]),
  });
  const runMs = now() - tRun;
  const logits = out.logits ?? out[Object.keys(out)[0]];
  const dims = logits.dims;
  if (dims.length !== 2 || dims[0] !== 1 || dims[1] !== batch.S) {
    throw new Error(
      `clef: invalid logits shape [${dims}] for ${batch.Q} questions with ${batch.S} option slots`);
  }
  const probs = [];
  for (let q = 0; q < batch.Q; q++) {
    const row = Array.from(
      { length: batch.counts[q] },
      (_, k) => Number(logits.data[q * batch.K + k]));
    probs.push(softmaxWithTemperature(row, 1));
  }
  let prompt;
  try {
    prompt = tok.decode(record.ids, { skip_special_tokens: false });
  } catch {
    prompt = record.ids.join(" ");
  }
  return {
    answers: clefAnswers({ probs, questions: normalized }),
    truncated: record.truncated,
    length: record.length,
    prompts: [prompt],
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createClefDecider(opts = {}) {
  const runtime = await openClefRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runClefDecide(runtime, state, questions)),
    async dispose() {
      try { await runtime.session.release?.(); } catch (error) { reportOptionalFailure(error); }
    },
  };
}
