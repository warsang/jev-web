import { normalizeQuestions } from "../questions.mjs";
import { answersFromScores } from "../answers.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchCachedJson, fetchOnnxExternalDataFiles,
} from "../fetch.mjs";
import { resolveDtype } from "../config.mjs";
import {
  KEV_DEFAULT_MODEL, KEV_DEFAULT_REVISION, KEV_FALLBACK, KEV_VARIANTS,
} from "./constants.mjs";
import { escapeKevText, packKevSequence } from "./protocol.mjs";

function resolveKevVariant({ model, revision, variant }) {
  if (!variant) return { model, revision };
  const v = KEV_VARIANTS[variant];
  if (!v) throw new TypeError(`kev: unknown variant "${variant}" (0.6b, 4b)`);
  return { model: v.model, revision: v.revision };
}

function renderKevContent(content) {
  if (typeof content === "string") return content.trim();
  return JSON.stringify(content);
}

async function loadKevSettings({ configUrl, model, revision, fetchImpl }) {
  let kevCfg;
  try {
    kevCfg = (await fetchCachedJson(
      configUrl ?? hfUrl(model, revision, "", "config.json"),
      { fetchImpl },
    ))?.kev ?? {};
  } catch (e) {
    throw new Error(`kev: config fetch failed (${e?.message ?? e})`, { cause: e });
  }
  return {
    delimiters: { ...KEV_FALLBACK.delimiters, ...(kevCfg.delimiters ?? {}) },
    limits: {
      max_state_tokens: kevCfg.max_state_tokens ?? KEV_FALLBACK.max_state_tokens,
      max_branch_tokens: kevCfg.max_branch_tokens ?? KEV_FALLBACK.max_branch_tokens,
      max_options: kevCfg.max_options ?? KEV_FALLBACK.max_options,
    },
  };
}

async function loadKevTokenizer({ tf, model, revision, delimiters, report }) {
  const tok = await tf.AutoTokenizer.from_pretrained(model, {
    revision,
    progress_callback: report("tokenizer"),
  });
  const rawEncode = (text) =>
    Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);
  const encode = (text) => rawEncode(escapeKevText(text));
  const delims = Object.fromEntries(
    Object.entries(delimiters).map(([k, t]) => {
      const ids = rawEncode(t);
      if (ids.length !== 1) throw new Error(`kev: delimiter ${t} is not a single token`);
      return [k, ids[0]];
    }),
  );
  return { tok, encode, delims };
}

async function openKevSession({
  createSession, url, executionProviders, resolvedDevice, onProgress,
}) {
  try {
    const session = await createSession(url, {
      executionProviders,
      graphOptimizationLevel: "all",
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

async function openKevRuntime(opts = {}) {
  const {
    model = KEV_DEFAULT_MODEL,
    revision = KEV_DEFAULT_REVISION,
    variant = null,
    modelFile = null,
    configUrl = null,
    modelUrl = null,
    ort = null,
    transformers = null,
    fetchImpl = fetch,
    wasmPaths = null,
    device = "auto",
    dtype = "auto",
    sessionFactory = null,
    onProgress = null,
    scope = globalThis,
  } = opts;
  const resolved = resolveKevVariant({ model, revision, variant });
  const ortMod = ort ?? (await import("onnxruntime-web"));
  const tf = transformers ?? (await import("@huggingface/transformers"));
  if (wasmPaths) {
    try { ortMod.env.wasm.wasmPaths = wasmPaths; } catch (error) { reportOptionalFailure(error); }
  }
  const resolvedDevice = device !== "auto"
    ? device
    : (scope?.navigator?.gpu ? "webgpu" : "wasm");
  const resolvedDtype = resolveDtype(resolvedDevice, dtype);
  const executionProviders = resolvedDevice === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];
  const report = (phase) => (p) =>
    onProgress?.({ phase, file: p?.file ?? null, loaded: p?.loaded ?? null, total: p?.total ?? null });

  const { delimiters, limits } = await loadKevSettings({
    configUrl, model: resolved.model, revision: resolved.revision, fetchImpl,
  });
  const { encode, delims } = await loadKevTokenizer({
    tf, model: resolved.model, revision: resolved.revision, delimiters, report,
  });

  const qfile = modelFile ?? (resolvedDtype === "q4f16" ? "model_q4f16.onnx" : "model_q4.onnx");
  const url = modelUrl ?? hfUrl(resolved.model, resolved.revision, "onnx", qfile);
  const createSession = sessionFactory
    ?? (async (u, sessionOpts) => {
      const modelBytes = await fetchCachedBytes(u, {
        fetchImpl, onProgress: (p) => onProgress?.(p), persist: true,
      });
      const external = await fetchOnnxExternalDataFiles(u, {
        modelBytes, fetchImpl, onProgress: (p) => onProgress?.(p),
      });
      const options = external.length ? { ...sessionOpts, externalData: external } : sessionOpts;
      return ortMod.InferenceSession.create(modelBytes, options);
    });
  const { session, activeDevice } = await openKevSession({
    createSession, url, executionProviders, resolvedDevice, onProgress,
  });

  const info = {
    family: "kev",
    model: resolved.model,
    revision: resolved.revision,
    device: activeDevice,
    dtype: resolvedDtype,
    tasks: ["choice", "noul", "score"],
    limits,
  };
  return { ortMod, session, encode, delims, limits, info };
}

async function runKevDecide(runtime, state, questions) {
  const { ortMod, session, encode, delims, limits } = runtime;
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  for (const [i, q] of normalized.entries()) {
    if (q.options.length > limits.max_options) {
      throw new TypeError(`questions[${i}]: kev supports at most ${limits.max_options} options`);
    }
  }
  const stateText = renderKevContent(state);
  const { tokens, groups, truncated } = packKevSequence({
    stateText, questions: normalized, encode, delims, limits,
  });

  const n = tokens.length;
  const inputIds = new ortMod.Tensor("int64", BigInt64Array.from(tokens, BigInt), [1, n]);
  const attentionMask = new ortMod.Tensor("int64", new BigInt64Array(n).fill(1n), [1, n]);
  const tRun = now();
  const out = await session.run({ input_ids: inputIds, attention_mask: attentionMask });
  const runMs = now() - tRun;
  const outLogits = out.logits ?? out[Object.keys(out)[0]];
  if (outLogits.dims.length !== 2 || outLogits.dims[0] !== 1 || outLogits.dims[1] !== n) {
    throw new Error("kev: invalid model logits shape");
  }
  const scores = Array.from(outLogits.data, Number);
  const flat = [];
  const flatGroups = groups.map((ends) => ends.map((pos) => {
    flat.push(scores[pos]);
    return flat.length - 1;
  }));
  const answers = answersFromScores(flat, {
    questions: normalized,
    groups: flatGroups,
  });
  return {
    answers,
    truncated,
    length: n,
    prompts: normalized.map((q) => ({
      instructions: q.instructions,
      options: q.options,
    })),
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createKevDecider(opts = {}) {
  const runtime = await openKevRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runKevDecide(runtime, state, questions)),
    async dispose() {
      try { await runtime.session.release?.(); } catch (error) { reportOptionalFailure(error); }
    },
  };
}
