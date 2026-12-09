import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchCachedJson, fetchOnnxExternalData,
} from "../fetch.mjs";
import {
  DINAH_DEFAULT_FILE, DINAH_DEFAULT_MODEL, DINAH_DEFAULT_REVISION,
  DINAH_DEFAULTS,
} from "./constants.mjs";
import {
  dinahAnswersFromLogits, encodeDinahQuestions, packDinahBatch, renderDinahContent,
} from "./protocol.mjs";

async function loadDinahConfig(url, fetchImpl) {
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

function dinahConfig(config) {
  const dinah = config?.dinah ?? {};
  const calibration = dinah.calibration ?? {};
  return {
    maxLength: positiveInteger(dinah.max_length, DINAH_DEFAULTS.maxLen),
    padMultiple: positiveInteger(dinah.pad_multiple, DINAH_DEFAULTS.padMultiple),
    optToken: typeof dinah.opt_token === "string" ? dinah.opt_token : DINAH_DEFAULTS.optToken,
    optTokenId: positiveInteger(dinah.opt_token_id, DINAH_DEFAULTS.optTokenId),
    temperature: Array.isArray(calibration.temperature)
      ? calibration.temperature
      : DINAH_DEFAULTS.calibration.temperature,
    platt: Array.isArray(calibration.platt)
      ? calibration.platt
      : DINAH_DEFAULTS.calibration.platt,
  };
}

function dinahTokenId(tok, token) {
  const id = tok.convert_tokens_to_ids?.(token);
  if (!Number.isInteger(id) || id < 0) {
    throw new Error(`dinah: tokenizer has no ${token} token`);
  }
  return id;
}

async function openDinahSession({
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

async function openDinahRuntime(opts = {}) {
  const {
    model = DINAH_DEFAULT_MODEL,
    revision = DINAH_DEFAULT_REVISION,
    file = DINAH_DEFAULT_FILE,
    ort = null,
    transformers = null,
    fetchImpl = fetch,
    wasmPaths = null,
    device = "auto",
    sessionFactory = null,
    onProgress = null,
    batchSize = DINAH_DEFAULTS.batchSize,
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

  const configUrl = hfUrl(model, revision, "config.json");
  const config = await loadDinahConfig(configUrl, fetchImpl);
  const calibrationSource = config != null ? configUrl : null;
  const cfg = dinahConfig(config);
  const effMaxLen = Number.isFinite(maxLen) && maxLen > 0 ? maxLen : cfg.maxLength;
  const effBatchSize = positiveInteger(batchSize, DINAH_DEFAULTS.batchSize);

  const tok = await tf.AutoTokenizer.from_pretrained(model, {
    revision,
    progress_callback: () => {},
  });
  const encode = (text) =>
    Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);
  const clsId = dinahTokenId(tok, "[CLS]");
  const sepId = dinahTokenId(tok, "[SEP]");
  const padId = dinahTokenId(tok, "[PAD]");
  const optId = dinahTokenId(tok, cfg.optToken);
  if (optId !== cfg.optTokenId) {
    throw new Error(
      `dinah: tokenizer ${cfg.optToken} id ${optId} disagrees with config ${cfg.optTokenId}`);
  }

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
  const { session, activeDevice } = await openDinahSession({
    createSession,
    url: hfUrl(model, revision, file),
    executionProviders,
    resolvedDevice,
    onProgress,
  });

  const info = {
    family: "dinah",
    model,
    revision,
    file,
    device: activeDevice,
    maxLen: effMaxLen,
    calibrationSource,
  };
  return {
    ortMod,
    session,
    encode,
    tok,
    info,
    cfg,
    effMaxLen,
    effBatchSize,
    clsId,
    sepId,
    padId,
    optId,
  };
}

function dinahShapeText(dims) {
  return Array.isArray(dims) ? dims.join(",") : String(dims);
}

function dinahGraphOutputs(out, batch) {
  const logits = out.logits ?? out[Object.keys(out)[0]];
  const confLogit = out.conf_logit ?? out.confLogit ?? out[Object.keys(out)[1]];
  if (!logits || !confLogit) {
    throw new Error("dinah: the graph did not return logits and conf_logit");
  }
  const dims = logits.dims;
  if (!Array.isArray(dims) || dims.length !== 2 || dims[0] !== batch.B || dims[1] !== batch.n) {
    throw new Error(
      `dinah: invalid logits shape [${dinahShapeText(dims)}] for ${batch.B} questions with ${batch.n} option slots`);
  }
  const confDims = confLogit.dims;
  if (!Array.isArray(confDims) || confDims.length !== 1 || confDims[0] !== batch.B) {
    throw new Error(
      `dinah: invalid conf_logit shape [${dinahShapeText(confDims)}] for ${batch.B} questions`);
  }
  return { logits, confLogit };
}

async function runDinahDecide(runtime, state, questions) {
  const {
    ortMod, session, encode, tok, cfg, effMaxLen, effBatchSize,
    clsId, sepId, padId, optId,
  } = runtime;
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const stateText = renderDinahContent(state ?? "");
  const record = encodeDinahQuestions({
    encode,
    stateText,
    questions: normalized,
    maxLength: effMaxLen,
    padMultiple: cfg.padMultiple,
    clsId,
    sepId,
    optId,
  });
  const int64 = (arr, dims) => new ortMod.Tensor("int64", arr, dims);
  const bool = (arr, dims) => new ortMod.Tensor("bool", arr, dims);
  const logitsRows = [];
  const confLogits = [];
  let runMs = 0;
  for (let start = 0; start < record.rows.length; start += effBatchSize) {
    const rows = record.rows.slice(start, start + effBatchSize);
    const batch = packDinahBatch(rows, { padId, padMultiple: cfg.padMultiple });
    const tRun = now();
    const out = await session.run({
      ids: int64(batch.ids, [batch.B, batch.L]),
      pad_mask: bool(batch.padMask, [batch.B, batch.L]),
      opt_positions: int64(batch.optPositions, [batch.B, batch.n]),
      opt_mask: bool(batch.optMask, [batch.B, batch.n]),
      qtype: int64(batch.qtype, [batch.B]),
    });
    runMs += now() - tRun;
    const { logits, confLogit } = dinahGraphOutputs(out, batch);
    for (let i = 0; i < batch.B; i++) {
      logitsRows.push(Array.from(
        { length: batch.n },
        (_, j) => Number(logits.data[i * batch.n + j])));
      confLogits.push(Number(confLogit.data[i]));
    }
  }
  const answers = dinahAnswersFromLogits({
    logits: logitsRows,
    confLogits,
    questions: normalized,
    temperature: cfg.temperature,
    platt: cfg.platt,
  });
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

export async function createDinahDecider(opts = {}) {
  const runtime = await openDinahRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runDinahDecide(runtime, state, questions)),
    async dispose() {
      try {
        await runtime.session.release?.();
      } catch (error) {
        reportOptionalFailure(error);
      }
    },
  };
}
