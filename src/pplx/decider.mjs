import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchCachedJson, fetchOnnxExternalDataFiles,
} from "../fetch.mjs";
import {
  PPLX_CODES, PPLX_CONV_DIMS, PPLX_DEFAULT_FILE, PPLX_DEFAULT_MODEL,
  PPLX_DEFAULT_REVISION, PPLX_DEFAULTS, PPLX_DIM_SYMBOLS, PPLX_MARKER,
  PPLX_PROTOCOL_TEMPLATE, PPLX_PROTOCOL_VERSION, PPLX_RECURRENT_DIMS,
  PPLX_SEPARATOR, PPLX_STATE_LAYERS, PPLX_TEMPERATURE,
} from "./constants.mjs";
import {
  pplxAnswersFromLogits, pplxContextText, pplxOptionKeys, pplxQuestionDef, pplxQuestionText,
} from "./protocol.mjs";

async function loadPplxJson(url, fetchImpl) {
  try {
    return await fetchCachedJson(url, { fetchImpl, nullOn404: true });
  } catch (error) {
    reportOptionalFailure(error);
    return null;
  }
}

function validatePplxJoint(joint) {
  if (joint === null) return;
  if (joint.version !== PPLX_PROTOCOL_VERSION
    || joint.template !== PPLX_PROTOCOL_TEMPLATE
    || joint.marker !== PPLX_MARKER
    || joint.separator !== PPLX_SEPARATOR) {
    throw new TypeError(
      `pplx: the checkpoint does not declare the ${PPLX_PROTOCOL_TEMPLATE} version ${PPLX_PROTOCOL_VERSION} protocol`);
  }
}

function validatePplxDecisionConfig(config) {
  if (config === null) return;
  if (config.format_version !== undefined && config.format_version !== 2) {
    throw new TypeError(`pplx: unsupported decision_config format_version ${config.format_version}`);
  }
  if (config.attention_mode !== undefined && config.attention_mode !== "noncausal_full_attention") {
    throw new TypeError(`pplx: unsupported attention_mode ${config.attention_mode}`);
  }
  if (Array.isArray(config.codes)) {
    const matches = config.codes.length === PPLX_CODES.length
      && config.codes.every((code, index) => code === PPLX_CODES[index]);
    if (!matches) throw new TypeError("pplx: the checkpoint answer codes differ from the pinned table");
  }
}

async function loadPplxSettings({ model, revision, fetchImpl }) {
  const decisionUrl = hfUrl(model, revision, "decision_config.json");
  const decision = await loadPplxJson(decisionUrl, fetchImpl);
  const joint = await loadPplxJson(hfUrl(model, revision, "joint_config.json"), fetchImpl);
  validatePplxJoint(joint);
  validatePplxDecisionConfig(decision);
  return {
    temperature: Number.isFinite(decision?.temperature) && decision.temperature > 0
      ? decision.temperature
      : PPLX_TEMPERATURE,
    configSource: decision === null ? null : decisionUrl,
  };
}

async function openPplxTokenizer({ tf, model, revision }) {
  const tok = await tf.AutoTokenizer.from_pretrained(model, {
    revision,
    progress_callback: () => {},
  });
  const encode = (text) =>
    Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);
  const single = (token) => {
    const ids = encode(token);
    if (ids.length !== 1) throw new Error(`pplx: ${token} is not a single token`);
    return ids[0];
  };
  return { tok, encode, markerId: single(PPLX_MARKER), separatorId: single(PPLX_SEPARATOR) };
}

function makePplxSessionLoader({
  sessionFactory, ortMod, fetchImpl, onProgress, model, revision,
  executionProviders, resolvedDevice,
}) {
  const createSession = sessionFactory
    ?? (async (url, options) => {
      const modelBytes = await fetchCachedBytes(url, {
        fetchImpl, onProgress: (progress) => onProgress?.(progress), persist: true,
      });
      const external = await fetchOnnxExternalDataFiles(url, {
        modelBytes, fetchImpl, onProgress: (progress) => onProgress?.(progress),
      });
      return ortMod.InferenceSession.create(
        modelBytes, external.length ? { ...options, externalData: external } : options);
    });
  return async (file) => {
    const url = hfUrl(model, revision, file);
    try {
      const session = await createSession(url, {
        executionProviders, graphOptimizationLevel: "all",
      });
      return { session, activeDevice: resolvedDevice };
    } catch (error) {
      if (resolvedDevice !== "webgpu") throw error;
      onProgress?.({ phase: `webgpu unavailable (${error?.message ?? error}) — retrying on wasm` });
      const session = await createSession(url, {
        executionProviders: ["wasm"], graphOptimizationLevel: "all",
      });
      return { session, activeDevice: "wasm" };
    }
  };
}

function pplxInputMetadata(session) {
  const metadata = session?.inputMetadata;
  if (Array.isArray(metadata)) return metadata;
  if (metadata && typeof metadata[Symbol.iterator] === "function") {
    return [...metadata].map((entry) =>
      (Array.isArray(entry) ? { ...entry[1], name: entry[1]?.name ?? entry[0] } : entry));
  }
  return [];
}

function pplxDimension(dim) {
  if (Object.hasOwn(PPLX_DIM_SYMBOLS, dim)) return PPLX_DIM_SYMBOLS[dim];
  const value = Number(dim);
  if (!Number.isInteger(value) || value < 0) {
    throw new TypeError(`pplx: unsupported graph dimension ${JSON.stringify(dim)}`);
  }
  return value;
}

export function pplxStateInputs(session, Tensor) {
  const entries = pplxInputMetadata(session)
    .filter((entry) => typeof entry?.name === "string" && entry.name.startsWith("past."));
  const specs = entries.length
    ? entries.map((entry) => {
      const dims = entry.dims ?? entry.shape;
      if (!Array.isArray(dims)) {
        throw new TypeError(`pplx: graph input ${entry.name} has no dimensions`);
      }
      return { name: entry.name, dims: dims.map(pplxDimension) };
    })
    : PPLX_STATE_LAYERS.flatMap((layer) => [
      { name: `past.${layer}.conv`, dims: PPLX_CONV_DIMS },
      { name: `past.${layer}.recurrent`, dims: PPLX_RECURRENT_DIMS },
    ]);
  return Object.fromEntries(specs.map(({ name, dims }) => {
    const size = dims.reduce((total, dim) => total * dim, 1);
    return [name, new Tensor("float32", new Float32Array(size), dims)];
  }));
}

async function openPplxRuntime(opts = {}) {
  const {
    model = PPLX_DEFAULT_MODEL,
    revision = PPLX_DEFAULT_REVISION,
    file = PPLX_DEFAULT_FILE,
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
  const settings = await loadPplxSettings({ model, revision, fetchImpl });
  const tokenizer = await openPplxTokenizer({ tf, model, revision });
  const openSession = makePplxSessionLoader({
    sessionFactory, ortMod, fetchImpl, onProgress, model, revision,
    executionProviders, resolvedDevice,
  });
  const opened = await openSession(file);
  const info = {
    family: "pplx",
    model,
    revision,
    file,
    device: opened.activeDevice,
    maxLen: Number.isFinite(maxLen) && maxLen > 0 ? maxLen : PPLX_DEFAULTS.maxLen,
    temperature: settings.temperature,
    configSource: settings.configSource,
  };
  return {
    ortMod,
    session: opened.session,
    info,
    encode: tokenizer.encode,
    markerId: tokenizer.markerId,
    separatorId: tokenizer.separatorId,
    effMaxLen: info.maxLen,
    effTemperature: settings.temperature,
    stateInputs: pplxStateInputs(opened.session, ortMod.Tensor),
  };
}

function pplxPositionIds(ortMod, length) {
  const data = new BigInt64Array(3 * length);
  for (let section = 0; section < 3; section++) {
    for (let index = 0; index < length; index++) {
      data[section * length + index] = BigInt(index);
    }
  }
  return new ortMod.Tensor("int64", data, [3, 1, length]);
}

async function runPplxForward(runtime, ids, optionCount) {
  const { ortMod, session } = runtime;
  const out = await session.run({
    input_ids: new ortMod.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]),
    position_ids: pplxPositionIds(ortMod, ids.length),
    ...runtime.stateInputs,
  });
  const logits = out.logits ?? out[Object.keys(out)[0]];
  if (!logits || !Array.isArray(logits.dims) || logits.dims.length !== 3
    || logits.dims[0] !== 1 || logits.dims[1] !== 1) {
    throw new Error(`pplx: invalid logits shape [${logits?.dims}]`);
  }
  if (logits.dims[2] < optionCount) {
    throw new Error(`pplx: the readout returned ${logits.dims[2]} rows for ${optionCount} options`);
  }
  return Array.from({ length: optionCount }, (_, index) => Number(logits.data[index]));
}

async function runPplxDecide(runtime, state, questions) {
  const {
    encode, markerId, separatorId, effMaxLen, effTemperature,
  } = runtime;
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const plans = normalized.map((question) => {
    const def = pplxQuestionDef(question);
    const context = pplxContextText(state);
    const questionText = pplxQuestionText(def);
    const ids = [...encode(context), separatorId, ...encode(questionText), markerId];
    if (ids.length > effMaxLen) {
      throw new RangeError(
        `pplx: a question prompt has ${ids.length} tokens, over the maximum context length of ${effMaxLen} tokens; nothing is truncated`);
    }
    return {
      ids,
      prompt: `${context}${PPLX_SEPARATOR}${questionText}${PPLX_MARKER}`,
      optionCount: pplxOptionKeys(def).length,
    };
  });

  const tRun = now();
  const rows = [];
  for (const plan of plans) {
    rows.push(await runPplxForward(runtime, plan.ids, plan.optionCount));
  }
  const runMs = now() - tRun;
  return {
    answers: pplxAnswersFromLogits({ logits: rows, questions: normalized, temperature: effTemperature }),
    truncated: false,
    length: plans.reduce((total, plan) => total + plan.ids.length, 0),
    prompts: plans.map((plan) => plan.prompt),
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createPplxDecider(opts = {}) {
  const runtime = await openPplxRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runPplxDecide(runtime, state, questions)),
    async dispose() {
      try {
        await runtime.session.release?.();
      } catch (error) {
        reportOptionalFailure(error);
      }
    },
  };
}
