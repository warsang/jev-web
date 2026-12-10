import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchCachedJson, fetchOnnxExternalDataFiles,
} from "../fetch.mjs";
import {
  JPT_DEFAULT_FILE, JPT_DEFAULT_MODEL, JPT_DEFAULT_REVISION, JPT_DEFAULTS, JPT_LETTERS,
} from "./constants.mjs";
import {
  buildJptPrompt, jptAnswersFromLogits, jptQuestionDef, jptStateInputs,
} from "./protocol.mjs";

async function loadJptConfig(url, fetchImpl) {
  try {
    return await fetchCachedJson(url, { fetchImpl, nullOn404: true });
  } catch (error) {
    reportOptionalFailure(error);
    return null;
  }
}

function jptSettings({ config, url, maxLen, temperature }) {
  const headDim = Number(config?.text_config?.head_dim);
  return {
    configSource: config != null ? url : null,
    kvCacheDim: Number.isFinite(headDim) && headDim > 0 ? headDim : JPT_DEFAULTS.kvCacheDim,
    effMaxLen: Number.isFinite(maxLen) && maxLen > 0 ? maxLen : JPT_DEFAULTS.maxLen,
    effTemperature: Number.isFinite(temperature) && temperature > 0
      ? temperature
      : (Number.isFinite(config?.temperature) && config.temperature > 0
        ? config.temperature
        : JPT_DEFAULTS.temperature),
  };
}

function jptLabelIds({ encode, count }) {
  const context = buildJptPrompt("", { type: "noul" });
  const base = encode(context);
  return JPT_LETTERS.slice(0, count).map((label) => {
    const full = encode(`${context} ${label}`);
    const fits = full.length === base.length + 1 && base.every((id, i) => full[i] === id);
    if (!fits) throw new Error(`jpt: label "${label}" is not one token after the answer marker`);
    return full[full.length - 1];
  });
}

async function openJptSession({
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

async function openJptRuntime(opts = {}) {
  const {
    model = JPT_DEFAULT_MODEL,
    revision = JPT_DEFAULT_REVISION,
    file = JPT_DEFAULT_FILE,
    ort = null,
    transformers = null,
    fetchImpl = fetch,
    wasmPaths = null,
    device = "auto",
    sessionFactory = null,
    onProgress = null,
    maxLen = null,
    temperature = null,
    scope = globalThis,
  } = opts;
  const ortMod = ort ?? (await import("onnxruntime-web"));
  const tf = transformers ?? (await import("@huggingface/transformers"));
  if (wasmPaths) {
    try {
      ortMod.env.wasm.wasmPaths = wasmPaths;
    } catch (error) {
      reportOptionalFailure(error);
    }
  }
  const resolvedDevice = device !== "auto"
    ? device
    : (scope?.navigator?.gpu ? "webgpu" : "wasm");
  const executionProviders = resolvedDevice === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];

  const url = hfUrl(model, revision, "config.json");
  const config = await loadJptConfig(url, fetchImpl);
  const settings = jptSettings({ config, url, maxLen, temperature });

  const tok = await tf.AutoTokenizer.from_pretrained(model, {
    revision,
    progress_callback: () => {},
  });
  const encode = (text) =>
    Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);
  const decode = (ids) => {
    try {
      return tok.decode(Array.from(ids), { skip_special_tokens: false });
    } catch {
      return Array.from(ids).join(" ");
    }
  };
  const labelCache = { count: 0, ids: [] };
  const labelsFor = (count) => {
    if (count > labelCache.count) {
      labelCache.ids = jptLabelIds({ encode, count });
      labelCache.count = count;
    }
    return labelCache.ids;
  };

  const report = (progress) => onProgress?.(progress);
  const createSession = sessionFactory
    ?? (async (u, sessionOpts) => {
      const modelBytes = await fetchCachedBytes(u, {
        fetchImpl, onProgress: report, persist: true,
      });
      const external = await fetchOnnxExternalDataFiles(u, {
        modelBytes, fetchImpl, onProgress: report,
      });
      const options = external.length ? { ...sessionOpts, externalData: external } : sessionOpts;
      return ortMod.InferenceSession.create(modelBytes, options);
    });
  const { session, activeDevice } = await openJptSession({
    createSession,
    url: hfUrl(model, revision, file),
    executionProviders,
    resolvedDevice,
    onProgress,
  });

  return {
    ortMod,
    session,
    encode,
    decode,
    labelsFor,
    kvCacheDim: settings.kvCacheDim,
    effMaxLen: settings.effMaxLen,
    effTemperature: settings.effTemperature,
    info: {
      family: "jpt",
      model,
      revision,
      file,
      device: activeDevice,
      maxLen: settings.effMaxLen,
      temperature: settings.effTemperature,
      configSource: settings.configSource,
    },
  };
}

function jptFloat16(bits) {
  const sign = (bits & 0x8000) ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : NaN;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

function jptLogitAt(logits, index) {
  const value = logits.type === "float16" && logits.data instanceof Uint16Array
    ? jptFloat16(logits.data[index])
    : Number(logits.data[index]);
  return Number.isFinite(value) ? value : -Infinity;
}

function jptReadOptions(logits, { length, vocab, labelIds, count }) {
  const offset = (length - 1) * vocab;
  return Array.from({ length: count }, (_, k) => {
    const id = labelIds[k];
    if (!(Number.isInteger(id) && id >= 0 && id < vocab)) {
      throw new Error(`jpt: option ${k} token ${id} is outside the ${vocab}-token vocabulary`);
    }
    return jptLogitAt(logits, offset + id);
  });
}

async function runJptDecide(runtime, state, questions) {
  const {
    ortMod, session, encode, decode, labelsFor, kvCacheDim, effMaxLen, effTemperature,
  } = runtime;
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const defs = normalized.map((question) => jptQuestionDef(question));
  const idsList = normalized.map((question) => {
    const ids = encode(buildJptPrompt(state, question));
    if (ids.length > effMaxLen) {
      throw new RangeError(
        `jpt: a question prompt has ${ids.length} tokens, over the maximum context length of ${effMaxLen} tokens; nothing is truncated`);
    }
    return ids;
  });

  const tRun = now();
  const rows = [];
  for (const [i, ids] of idsList.entries()) {
    const specs = jptStateInputs(session.inputMetadata, {
      ids, dims: { kv_cache_dim: kvCacheDim },
    });
    const feeds = Object.fromEntries(
      specs.map((spec) => [spec.name, new ortMod.Tensor(spec.type, spec.data, spec.dims)]));
    const out = await session.run(feeds);
    const logits = out.logits ?? out[Object.keys(out)[0]];
    if (!logits) throw new Error("jpt: the graph did not return logits");
    const dims = Array.from(logits.dims ?? [], Number);
    if (dims.length !== 3 || dims[0] !== 1 || dims[1] !== ids.length || !(dims[2] > 0)) {
      throw new Error(
        `jpt: invalid logits shape [${dims.join(",")}] for ${ids.length} tokens`);
    }
    const vocab = dims[2];
    const labelIds = labelsFor(defs[i].keys.length);
    rows.push(jptReadOptions(logits, {
      length: ids.length, vocab, labelIds, count: defs[i].keys.length,
    }));
  }
  const runMs = now() - tRun;
  return {
    answers: jptAnswersFromLogits({
      logits: rows, questions: normalized, temperature: effTemperature,
    }),
    truncated: false,
    length: idsList.reduce((total, ids) => total + ids.length, 0),
    prompts: idsList.map((ids) => decode(ids)),
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createJptDecider(opts = {}) {
  const runtime = await openJptRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runJptDecide(runtime, state, questions)),
    async dispose() {
      try {
        await runtime.session.release?.();
      } catch (error) {
        reportOptionalFailure(error);
      }
    },
  };
}
