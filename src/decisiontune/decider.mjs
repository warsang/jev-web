import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchOnnxExternalData,
} from "../fetch.mjs";
import {
  DECISIONTUNE_DEFAULT_FILE, DECISIONTUNE_DEFAULT_MODEL,
  DECISIONTUNE_DEFAULT_REVISION, DECISIONTUNE_DEFAULTS, DECISIONTUNE_MAX_LEN,
} from "./constants.mjs";
import {
  decisionTuneAnswersFromLogits, encodeDecisionTuneQuestion,
} from "./protocol.mjs";

function specialTokenId(tok, token) {
  const id = tok.convert_tokens_to_ids(token);
  if (!Number.isInteger(id) || id < 0) {
    throw new Error(`decisiontune: tokenizer did not resolve ${token}`);
  }
  return id;
}

async function openDecisionTuneSession({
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

async function openDecisionTuneRuntime(opts = {}) {
  const {
    model = DECISIONTUNE_DEFAULT_MODEL,
    revision = DECISIONTUNE_DEFAULT_REVISION,
    file = DECISIONTUNE_DEFAULT_FILE,
    ort = null,
    transformers = null,
    fetchImpl = fetch,
    wasmPaths = null,
    device = "auto",
    sessionFactory = null,
    onProgress = null,
    maxLen = DECISIONTUNE_DEFAULTS.maxLen,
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

  const tok = await tf.AutoTokenizer.from_pretrained(model, {
    revision,
    progress_callback: () => {},
  });
  const encode = (text) =>
    Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);
  const clsId = specialTokenId(tok, "[CLS]");
  const sepId = specialTokenId(tok, "[SEP]");
  const maskId = specialTokenId(tok, "[MASK]");

  const createSession = sessionFactory
    ?? (async (u, sessionOpts) => {
      const bytes = await fetchCachedBytes(u, {
        fetchImpl, onProgress: (p) => onProgress?.(p), persist: true,
      });
      const external = await fetchOnnxExternalData(u, { fetchImpl });
      const options = external ? { ...sessionOpts, externalData: [external] } : sessionOpts;
      return ortMod.InferenceSession.create(bytes, options);
    });
  const effMaxLen = Number.isFinite(maxLen) && maxLen > 0 ? maxLen : DECISIONTUNE_MAX_LEN;
  const { session, activeDevice } = await openDecisionTuneSession({
    createSession, url: hfUrl(model, revision, file),
    executionProviders, resolvedDevice, onProgress,
  });

  const info = {
    family: "decisiontune",
    model,
    revision,
    file,
    device: activeDevice,
    maxLen: effMaxLen,
  };
  return { ortMod, session, encode, tok, info, clsId, sepId, maskId, maxLen: effMaxLen };
}

async function runDecisionTuneDecide(runtime, state, questions) {
  const {
    ortMod, session, encode, tok, clsId, sepId, maskId, maxLen,
  } = runtime;
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const items = normalized.map((question) => encodeDecisionTuneQuestion({
    encode, state, question, clsId, sepId, maskId, maxLen,
  }));
  const int64 = (arr, dims) =>
    new ortMod.Tensor("int64", BigInt64Array.from(arr, BigInt), dims);

  const logits = [];
  const tRun = now();
  for (const item of items) {
    const out = await session.run({
      input_ids: int64(item.ids, [1, item.ids.length]),
      attention_mask: int64(item.ids.map(() => 1), [1, item.ids.length]),
      positions: int64(item.positions, [item.positions.length]),
    });
    const row = out.logits ?? out[Object.keys(out)[0]];
    const dims = row.dims;
    if (dims.length !== 1 || dims[0] !== item.positions.length) {
      throw new Error(
        `decisiontune: invalid logits shape [${dims}] for ${item.positions.length} options`);
    }
    logits.push(Array.from(row.data, Number));
  }
  const runMs = now() - tRun;

  const answers = decisionTuneAnswersFromLogits({ logits, questions: normalized });
  let prompt;
  try {
    prompt = tok.decode(items[0].ids, { skip_special_tokens: false });
  } catch {
    prompt = items[0].ids.join(" ");
  }
  return {
    answers,
    truncated: false,
    length: Math.max(...items.map((item) => item.length)),
    prompts: [prompt],
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createDecisionTuneDecider(opts = {}) {
  const runtime = await openDecisionTuneRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runDecisionTuneDecide(runtime, state, questions)),
    async dispose() {
      try { await runtime.session.release?.(); } catch (error) { reportOptionalFailure(error); }
    },
  };
}
