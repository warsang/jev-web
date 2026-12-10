import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchCachedJson, fetchOnnxExternalData,
} from "../fetch.mjs";
import {
  STARTLUX_DECISION_CONFIG_FILE, STARTLUX_DEFAULT_FILE, STARTLUX_DEFAULT_MAX_LEN,
  STARTLUX_DEFAULT_MODEL, STARTLUX_DEFAULT_REVISION, STARTLUX_DEFAULTS,
  STARTLUX_MAX_OPTIONS, STARTLUX_MODEL_CONFIG_FILE, STARTLUX_TEMPERATURES,
  STARTLUX_WIDE_CHOICE,
} from "./constants.mjs";
import {
  buildStartLuxPrompt, startLuxAnswers, startLuxCombineWide, startLuxProbabilities,
  startLuxQuestionDef, startLuxWideChoice, startLuxWideGroups,
} from "./protocol.mjs";

async function loadStartLuxJson(url, fetchImpl) {
  try {
    return await fetchCachedJson(url, { fetchImpl, nullOn404: true });
  } catch (error) {
    reportOptionalFailure(error);
    return null;
  }
}

function startLuxTemperatures(config) {
  const source = config?.temperature_by_type;
  const merged = { ...STARTLUX_TEMPERATURES };
  if (source !== null && typeof source === "object") {
    for (const [type, value] of Object.entries(source)) {
      if (Number.isFinite(value) && value > 0) merged[type] = Number(value);
    }
  }
  return merged;
}

function startLuxSettings({ config, modelConfig, decisionUrl, maxLen }) {
  const context = Number.isFinite(modelConfig?.text_config?.max_position_embeddings)
    ? modelConfig.text_config.max_position_embeddings
    : (Number.isFinite(modelConfig?.max_position_embeddings)
      ? modelConfig.max_position_embeddings
      : STARTLUX_DEFAULT_MAX_LEN);
  const requested = Number.isFinite(maxLen) && maxLen > 0 ? maxLen : STARTLUX_DEFAULTS.maxLen;
  const effMaxLen = Number.isFinite(requested) ? Math.min(context, Math.trunc(requested)) : context;
  const maxOptions = Number.isInteger(config?.max_options_per_pass)
    && config.max_options_per_pass >= 2
    ? Math.min(config.max_options_per_pass, STARTLUX_MAX_OPTIONS)
    : STARTLUX_MAX_OPTIONS;
  const wide = { ...STARTLUX_WIDE_CHOICE };
  if (config?.wide_choice !== null && typeof config?.wide_choice === "object") {
    const { group, keep, residual } = config.wide_choice;
    if (Number.isInteger(group) && group >= 1) wide.group = Math.min(group, maxOptions);
    if (Number.isInteger(keep) && keep >= 1) wide.keep = Math.min(keep, wide.group);
    if (Number.isFinite(residual) && residual >= 0 && residual < 1) wide.residual = residual;
  }
  return {
    effMaxLen,
    maxOptions,
    wide,
    temperatures: startLuxTemperatures(config),
    configSource: config != null ? decisionUrl : null,
  };
}

async function openStartLuxSession({
  createSession, url, executionProviders, resolvedDevice, onProgress,
}) {
  try {
    return await createSession(url, {
      executionProviders, graphOptimizationLevel: "all",
    });
  } catch (error) {
    if (resolvedDevice !== "webgpu") throw error;
    const detail = typeof error?.message === "string" ? error.message : String(error);
    onProgress?.({ phase: `webgpu unavailable (${detail}) — retrying on wasm` });
    return createSession(url, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  }
}

async function openStartLuxRuntime(opts = {}) {
  const {
    model = STARTLUX_DEFAULT_MODEL,
    revision = STARTLUX_DEFAULT_REVISION,
    file = STARTLUX_DEFAULT_FILE,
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
    try { ortMod.env.wasm.wasmPaths = wasmPaths; } catch (error) { reportOptionalFailure(error); }
  }
  const resolvedDevice = builtinOrt
    ? "wasm"
    : device !== "auto"
      ? device
      : (scope?.navigator?.gpu ? "webgpu" : "wasm");
  const executionProviders = resolvedDevice === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];

  const decisionUrl = hfUrl(model, revision, STARTLUX_DECISION_CONFIG_FILE);
  const modelConfigUrl = hfUrl(model, revision, STARTLUX_MODEL_CONFIG_FILE);
  const [config, modelConfig] = await Promise.all([
    loadStartLuxJson(decisionUrl, fetchImpl),
    loadStartLuxJson(modelConfigUrl, fetchImpl),
  ]);
  const settings = startLuxSettings({ config, modelConfig, decisionUrl, maxLen });

  const tok = await tf.AutoTokenizer.from_pretrained(model, {
    revision,
    progress_callback: () => {},
  });
  const encode = (text) =>
    Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);

  const createSession = sessionFactory
    ?? (async (url, sessionOpts) => {
      const bytes = await fetchCachedBytes(url, {
        fetchImpl, onProgress: (progress) => onProgress?.(progress), persist: true,
      });
      const external = await fetchOnnxExternalData(url, { fetchImpl });
      const options = external ? { ...sessionOpts, externalData: [external] } : sessionOpts;
      return ortMod.InferenceSession.create(bytes, options);
    });
  const session = await openStartLuxSession({
    createSession, url: hfUrl(model, revision, file),
    executionProviders, resolvedDevice, onProgress,
  });

  const info = {
    family: "startlux",
    model,
    revision,
    file,
    device: resolvedDevice,
    maxLen: settings.effMaxLen,
    temperatures: settings.temperatures,
    configSource: settings.configSource,
  };
  return {
    ortMod,
    session,
    encode,
    tok,
    info,
    temperatures: settings.temperatures,
    maxOptions: settings.maxOptions,
    wide: settings.wide,
    effMaxLen: settings.effMaxLen,
  };
}

function startLuxLogits(runtime, ids) {
  const { ortMod, session } = runtime;
  const input = new ortMod.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]);
  return session.run({ input_ids: input });
}

function startLuxLetterLogits(runtime, output) {
  const logits = output.letter_logits ?? output[Object.keys(output)[0]];
  const dims = logits?.dims;
  if (!Array.isArray(dims) || dims.length !== 2 || dims[0] !== 1 || dims[1] !== STARTLUX_MAX_OPTIONS) {
    throw new Error(`startlux: invalid letter_logits shape [${dims}]`);
  }
  return logits.data;
}

async function startLuxRead(runtime, prompt, count, temperature) {
  const ids = runtime.encode(prompt);
  if (ids.length > runtime.effMaxLen) {
    throw new RangeError(
      `startlux: a question prompt has ${ids.length} tokens, over the maximum context length of `
      + `${runtime.effMaxLen} tokens; nothing is truncated`);
  }
  const output = await startLuxLogits(runtime, ids);
  const data = startLuxLetterLogits(runtime, output);
  const logits = Array.from({ length: count }, (_, slot) => Number(data[slot]));
  return { ids, probs: startLuxProbabilities(logits, temperature) };
}

function startLuxSubset(def, keys) {
  const byId = new Map(def.options.map((option) => [option.id, option]));
  return { ...def, options: keys.map((key) => byId.get(key)) };
}

function startLuxDecideIds(runtime, ids) {
  try {
    return runtime.tok.decode(Array.from(ids), { skip_special_tokens: false });
  } catch {
    return Array.from(ids).join(" ");
  }
}

async function runStartLuxDecide(runtime, state, questions) {
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const defs = normalized.map(startLuxQuestionDef);
  const probs = [];
  const prompts = [];
  const decoded = [];
  let length = 0;
  let runMs = 0;

  for (let index = 0; index < defs.length; index++) {
    const def = defs[index];
    const type = def.type;
    const keys = def.options.map((option) => option.id);
    if (type === "choice" && keys.length > runtime.maxOptions) {
      const groups = startLuxWideGroups(keys, runtime.wide.group);
      const groupProbs = [];
      const tStart = now();
      for (const group of groups) {
        const sub = startLuxSubset(def, group);
        const prompt = buildStartLuxPrompt(state, sub);
        const read = await startLuxRead(runtime, prompt, sub.options.length, runtime.temperatures.choice);
        groupProbs.push(read.probs);
        prompts.push(prompt);
        decoded.push(startLuxDecideIds(runtime, read.ids));
        length += read.ids.length;
      }
      const wide = startLuxWideChoice(keys, groupProbs, {
        group: runtime.wide.group,
        keep: runtime.wide.keep,
        maxOptions: runtime.maxOptions,
      });
      const finalDef = startLuxSubset(def, wide.finalists);
      const prompt = buildStartLuxPrompt(state, finalDef);
      const read = await startLuxRead(runtime, prompt, finalDef.options.length, runtime.temperatures.choice);
      prompts.push(prompt);
      decoded.push(startLuxDecideIds(runtime, read.ids));
      length += read.ids.length;
      const combined = startLuxCombineWide(wide.first, wide.finalists, read.probs, runtime.wide.residual);
      probs.push(keys.map((key) => combined[key]));
      runMs += now() - tStart;
      continue;
    }
    const prompt = buildStartLuxPrompt(state, def);
    const temperature = runtime.temperatures[type];
    const tStart = now();
    const read = await startLuxRead(runtime, prompt, keys.length, temperature);
    runMs += now() - tStart;
    prompts.push(prompt);
    decoded.push(startLuxDecideIds(runtime, read.ids));
    length += read.ids.length;
    probs.push(read.probs);
  }

  return {
    answers: startLuxAnswers({ probs, questions: normalized }),
    truncated: false,
    length,
    prompts: decoded,
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createStartLuxDecider(opts = {}) {
  const runtime = await openStartLuxRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runStartLuxDecide(runtime, state, questions)),
    async dispose() {
      try { await runtime.session.release?.(); } catch (error) { reportOptionalFailure(error); }
    },
  };
}
