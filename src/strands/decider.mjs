import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchOnnxExternalData,
} from "../fetch.mjs";
import {
  STRANDS_DEFAULT_FILE, STRANDS_DEFAULT_MAX_LEN, STRANDS_DEFAULT_MODEL,
  STRANDS_DEFAULT_REVISION, STRANDS_MAX_QUESTION_FRACTION, STRANDS_ORDINAL_SMOOTHING,
  STRANDS_TEMPERATURE, STRANDS_TEMPERATURE_BY_KIND, STRANDS_VARIANTS,
} from "./constants.mjs";
import { loadStrandsCalibration } from "./calibration.mjs";
import {
  buildStrandsBatch, collateStrandsItems,
} from "./batch.mjs";
import { renderStrandsQuestion, renderStrandsState } from "./protocol.mjs";
import { strandsAnswersFromLogits } from "./answers.mjs";

function resolveStrandsVariant({ model, revision, variant }) {
  if (!variant) return { model, revision };
  const v = STRANDS_VARIANTS[variant];
  if (!v) {
    throw new TypeError(
      `strands: unknown variant "${variant}" (${Object.keys(STRANDS_VARIANTS).join(", ")})`);
  }
  const isDefault = model === STRANDS_DEFAULT_MODEL && revision === STRANDS_DEFAULT_REVISION;
  return isDefault ? { model: v.model, revision: v.revision ?? null } : { model, revision };
}

function strandsSettings({
  calibration, maxLen, maxQuestionFraction, temperaturesByKind,
  temperature, ordinalSmoothing,
}) {
  const kindTemps = { ...calibration.temperaturesByKind };
  if (temperaturesByKind && typeof temperaturesByKind === "object") {
    for (const [kind, t] of Object.entries(temperaturesByKind)) {
      const value = Number(t);
      if (Number.isFinite(value) && value > 0) kindTemps[kind] = value;
    }
  }
  return {
    maxLen: Number.isFinite(maxLen) && maxLen > 0
      ? maxLen
      : (calibration.maxLen ?? STRANDS_DEFAULT_MAX_LEN),
    maxQuestionFraction: Number.isFinite(maxQuestionFraction) && maxQuestionFraction > 0
      ? maxQuestionFraction
      : STRANDS_MAX_QUESTION_FRACTION,
    temperature: Number.isFinite(temperature) && temperature > 0
      ? temperature
      : (calibration.temperature ?? STRANDS_TEMPERATURE),
    ordinalSmoothing: Number.isFinite(ordinalSmoothing) && ordinalSmoothing >= 0
      ? ordinalSmoothing
      : (calibration.ordinalSmoothing ?? STRANDS_ORDINAL_SMOOTHING),
    temperaturesByKind: { ...STRANDS_TEMPERATURE_BY_KIND, ...kindTemps },
  };
}

function strandsDecode(tok, ids) {
  try {
    return tok.decode(Array.from(ids), { skip_special_tokens: false });
  } catch {
    return Array.from(ids).join(" ");
  }
}

async function openStrandsSession({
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
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    return { session, activeDevice: "wasm" };
  }
}

async function openStrandsRuntime(opts = {}) {
  const {
    model = STRANDS_DEFAULT_MODEL,
    revision = STRANDS_DEFAULT_REVISION,
    variant = null,
    ort = null,
    transformers = null,
    fetchImpl = fetch,
    tokenizerModel = null,
    tokenizerRevision = null,
    calibrationModel = null,
    calibrationRevision = null,
    wasmPaths = null,
    device = "auto",
    sessionFactory = null,
    onProgress = null,
    maxLen = null,
    maxQuestionFraction = null,
    temperaturesByKind = null,
    temperature = null,
    ordinalSmoothing = null,
    modelUrl = null,
    modelFile = STRANDS_DEFAULT_FILE,
    scope = globalThis,
  } = opts;
  const resolved = resolveStrandsVariant({ model, revision, variant });
  const ortMod = ort ?? (await import("onnxruntime-web"));
  const tf = transformers ?? (await import("@huggingface/transformers"));
  if (wasmPaths) {
    try { ortMod.env.wasm.wasmPaths = wasmPaths; } catch (error) { reportOptionalFailure(error); }
  }

  const { calibration, source: configSource } = await loadStrandsCalibration({
    model: calibrationModel ?? resolved.model,
    revision: calibrationRevision ?? (calibrationModel ? "main" : resolved.revision),
    fetchImpl,
  });
  const eff = strandsSettings({
    calibration, maxLen, maxQuestionFraction, temperaturesByKind,
    temperature, ordinalSmoothing,
  });
  const resolvedDevice = device !== "auto"
    ? device
    : (scope?.navigator?.gpu ? "webgpu" : "wasm");
  const executionProviders = resolvedDevice === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];

  const report = (phase) => (p) =>
    onProgress?.({ phase, file: p?.file ?? null, loaded: p?.loaded ?? null, total: p?.total ?? null });

  const tok = await tf.AutoTokenizer.from_pretrained(tokenizerModel ?? resolved.model, {
    revision: tokenizerRevision ?? (tokenizerModel ? undefined : resolved.revision),
    progress_callback: report("tokenizer"),
  });
  const encode = (text, addSpecial = false) =>
    Array.from(tok(text, { add_special_tokens: addSpecial }).input_ids.data, Number);

  const url = modelUrl ?? hfUrl(resolved.model, resolved.revision, modelFile);
  const createSession = sessionFactory
    ?? (async (u, sessionOpts) => {
      const modelBytes = await fetchCachedBytes(u, {
        fetchImpl, onProgress: (p) => onProgress?.(p), persist: true,
      });
      const external = await fetchOnnxExternalData(u, {
        fetchImpl, onProgress: (p) => onProgress?.(p),
      });
      const options = external ? { ...sessionOpts, externalData: [external] } : sessionOpts;
      return ortMod.InferenceSession.create(modelBytes, options);
    });
  const { session, activeDevice } = await openStrandsSession({
    createSession, url, executionProviders, resolvedDevice, onProgress,
  });

  const info = {
    family: "strands-decider",
    model: resolved.model,
    revision: resolved.revision,
    device: activeDevice,
    maxLen: eff.maxLen,
    temperature: eff.temperature,
    temperaturesByKind: { ...eff.temperaturesByKind },
    ordinalSmoothing: eff.ordinalSmoothing,
    configSource,
  };
  return {
    ortMod, tok, session, encode, eff, info,
    decode: (ids) => strandsDecode(tok, ids),
  };
}

async function runStrandsDecide(runtime, state, questions) {
  const { ortMod, session, encode, decode, eff } = runtime;
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const rendered = normalized.map(renderStrandsQuestion);
  const stateText = renderStrandsState(state);
  const { items, truncated } = buildStrandsBatch({
    encode, stateText, rendered,
    maxLen: eff.maxLen, maxQuestionFraction: eff.maxQuestionFraction,
  });
  const b = collateStrandsItems(items);

  const tRun = now();
  const int64 = (arr, dims) => new ortMod.Tensor("int64", arr, dims);
  const out = await session.run({
    input_ids: int64(b.inputIds, [b.n, b.L]),
    attention_mask: int64(b.attention, [b.n, b.L]),
    answer_pos: int64(b.answerPos, [b.n]),
    option_pos: int64(b.optionPos, [b.n, b.K]),
  });
  const runMs = now() - tRun;
  const logits = out.logits ?? out[Object.keys(out)[0]];

  const answers = strandsAnswersFromLogits({
    logits: logits.data,
    rowWidth: b.K,
    questions: normalized,
    rendered,
    temperaturesByKind: eff.temperaturesByKind,
    temperature: eff.temperature,
    ordinalSmoothing: eff.ordinalSmoothing,
  });
  return {
    answers,
    truncated,
    length: Number(b.attention.reduce((a, v) => a + v, 0n)),
    prompts: items.map((it) => decode(it.ids)),
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createStrandsDecider(opts = {}) {
  const runtime = await openStrandsRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runStrandsDecide(runtime, state, questions)),
    async dispose() {
      try { await runtime.session.release?.(); } catch (error) { reportOptionalFailure(error); }
    },
  };
}
