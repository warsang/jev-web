import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchCachedJson, fetchOnnxExternalData,
} from "../fetch.mjs";
import {
  DECISION3_DEFAULT_BATCH_SIZE, DECISION3_DEFAULT_CODES, DECISION3_DEFAULT_MODEL,
  DECISION3_DEFAULT_REVISION, DECISION3_DEFAULTS, DECISION3_READOUT_FILE,
  DECISION3_TORSO_FILE, DECISION3_VARIANTS,
} from "./constants.mjs";
import {
  decision3Messages, normalizeDecision3Question, renderDecision3Chat,
} from "./protocol.mjs";
import { decision3ProbsFromLogits, decision3Answers } from "./answers.mjs";
import { packDecision3Batch } from "./batch.mjs";

function resolveDecision3Variant({ model, revision, variant, maxLen }) {
  if (!variant) return { model, revision, maxLen };
  const v = DECISION3_VARIANTS[variant];
  if (!v) throw new TypeError(`decision3: unknown variant "${variant}" (edge, lite, nano)`);
  return {
    model: v.model,
    revision: v.revision,
    maxLen: maxLen === null ? v.maxLength : maxLen,
  };
}

async function loadDecision3Config(url, fetchImpl) {
  try {
    return await fetchCachedJson(url, { fetchImpl, nullOn404: true });
  } catch (error) {
    reportOptionalFailure(error);
    return null;
  }
}

function decision3Settings({ config, url, codesOption, maxLen, temperature, batchSize }) {
  if (config?.format_id && config.format_id !== "d3-code-readout-v1") {
    throw new TypeError(`decision3: unsupported format_id "${config.format_id}"`);
  }
  const codes = codesOption ?? config?.codes ?? DECISION3_DEFAULT_CODES;
  if (!Array.isArray(codes) || codes.length < 2) {
    throw new TypeError("decision3: the answer-code table is missing");
  }
  return {
    codes,
    configSource: config != null ? url : null,
    effMaxLen: Number.isFinite(maxLen) && maxLen > 0
      ? maxLen
      : (config?.max_length ?? DECISION3_DEFAULTS.maxLen),
    effTemperature: Number.isFinite(temperature) && temperature > 0
      ? temperature
      : (Number.isFinite(config?.temperature) && config.temperature > 0
        ? config.temperature
        : DECISION3_DEFAULTS.temperature),
    effBatch: Math.max(1, Math.trunc(batchSize)),
  };
}

async function openDecision3Tokenizer({
  tf, tokenizerModel, tokenizerRevision, model, revision,
}) {
  const tok = await tf.AutoTokenizer.from_pretrained(tokenizerModel ?? model, {
    revision: tokenizerRevision ?? (tokenizerModel ? "main" : revision),
    progress_callback: () => {},
  });
  const encode = (text) =>
    Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);
  const renderChat = (messages) => {
    if (typeof tok.apply_chat_template === "function") {
      try {
        const rendered = tok.apply_chat_template(messages, {
          tokenize: false,
          add_generation_prompt: true,
          enable_thinking: false,
        });
        if (typeof rendered === "string") return rendered;
      } catch (error) { reportOptionalFailure(error); }
    }
    return renderDecision3Chat(messages[0].content, messages[1].content);
  };
  return { tok, encode, renderChat };
}

function makeDecision3Session({
  sessionFactory, ortMod, fetchImpl, onProgress, model, revision,
  executionProviders, resolvedDevice,
}) {
  const createSession = sessionFactory
    ?? (async (u, opts) => {
      const bytes = await fetchCachedBytes(u, {
        fetchImpl, onProgress: (p) => onProgress?.(p), persist: true,
      });
      const external = await fetchOnnxExternalData(u, { fetchImpl });
      const sessionOpts = external ? { ...opts, externalData: [external] } : opts;
      return ortMod.InferenceSession.create(bytes, sessionOpts);
    });
  return async (file) => {
    try {
      return await createSession(hfUrl(model, revision, file), {
        executionProviders, graphOptimizationLevel: "all",
      });
    } catch (e) {
      if (resolvedDevice !== "webgpu") throw e;
      onProgress?.({ phase: `webgpu unavailable (${e?.message ?? e}) — retrying on wasm` });
      return createSession(hfUrl(model, revision, file),
        { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    }
  };
}

async function openDecision3Runtime(opts = {}) {
  const {
    model = DECISION3_DEFAULT_MODEL,
    revision = DECISION3_DEFAULT_REVISION,
    variant = null,
    torsoFile = DECISION3_TORSO_FILE,
    readoutFile = DECISION3_READOUT_FILE,
    tokenizerModel = null,
    tokenizerRevision = null,
    configUrl = null,
    codes: codesOption = null,
    ort = null,
    transformers = null,
    fetchImpl = fetch,
    wasmPaths = null,
    device = "auto",
    sessionFactory = null,
    onProgress = null,
    maxLen = null,
    batchSize = DECISION3_DEFAULT_BATCH_SIZE,
    temperature = null,
    scope = globalThis,
  } = opts;
  const effective = resolveDecision3Variant({ model, revision, variant, maxLen });
  const ortMod = ort ?? (await import("onnxruntime-web"));
  const tf = transformers ?? (await import("@huggingface/transformers"));
  if (wasmPaths) {
    try { ortMod.env.wasm.wasmPaths = wasmPaths; } catch (error) { reportOptionalFailure(error); }
  }
  const resolvedDevice = device !== "auto"
    ? device
    : (scope?.navigator?.gpu ? "webgpu" : "wasm");
  const executionProviders = resolvedDevice === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];

  const url = configUrl ?? hfUrl(effective.model, effective.revision, "decision_config.json");
  const config = await loadDecision3Config(url, fetchImpl);
  const settings = decision3Settings({
    config, url, codesOption, maxLen: effective.maxLen, temperature, batchSize,
  });
  const tokenizer = await openDecision3Tokenizer({
    tf, tokenizerModel, tokenizerRevision,
    model: effective.model, revision: effective.revision,
  });
  const makeSession = makeDecision3Session({
    sessionFactory, ortMod, fetchImpl, onProgress,
    model: effective.model, revision: effective.revision,
    executionProviders, resolvedDevice,
  });
  const torso = await makeSession(torsoFile);
  const readout = await makeSession(readoutFile);
  const info = {
    family: "decision3",
    model: effective.model,
    revision: effective.revision,
    device: resolvedDevice,
    maxLen: settings.effMaxLen,
    batchSize: settings.effBatch,
    temperature: settings.effTemperature,
    codes: settings.codes.length,
    configSource: settings.configSource,
  };
  return {
    ortMod, torso, readout, info,
    tok: tokenizer.tok,
    encode: tokenizer.encode,
    renderChat: tokenizer.renderChat,
    codes: settings.codes,
    effMaxLen: settings.effMaxLen,
    effTemperature: settings.effTemperature,
    effBatch: settings.effBatch,
  };
}

function decodeDecision3Ids(tok, ids) {
  try {
    return tok.decode(Array.from(ids), { skip_special_tokens: false });
  } catch {
    return Array.from(ids).join(" ");
  }
}

async function runDecision3Part(runtime, part, partCounts) {
  const { ortMod, torso, readout, effTemperature } = runtime;
  const f32 = (arr, dims) => new ortMod.Tensor("float32", arr, dims);
  const int64 = (arr, dims) => new ortMod.Tensor("int64", BigInt64Array.from(arr, BigInt), dims);
  const batch = packDecision3Batch({
    sequences: part, counts: partCounts, padId: runtime.padId,
  });
  const torsoOut = await torso.run({
    input_ids: int64(batch.inputIds, [batch.B, batch.width]),
    attention_mask: int64(batch.attention, [batch.B, batch.width]),
  });
  const last = torsoOut.last ?? torsoOut[Object.keys(torsoOut)[0]];
  const readoutOut = await readout.run({
    last: f32(last.data, last.dims),
    counts: int64(partCounts, [batch.B]),
  });
  const logits = readoutOut.logits ?? readoutOut[Object.keys(readoutOut)[0]];
  if (logits.dims.length !== 2 || logits.dims[0] !== batch.B) {
    throw new Error(`decision3: invalid readout shape [${logits.dims}]`);
  }
  return decision3ProbsFromLogits({
    logits: logits.data,
    rowWidth: logits.dims[1],
    counts: partCounts,
    temperature: effTemperature,
  });
}

async function runDecision3Decide(runtime, state, questions) {
  const { encode, renderChat, codes, effMaxLen, effBatch, tok } = runtime;
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const metas = normalized.map((q) => normalizeDecision3Question(q));
  const sequences = metas.map((m) => {
    const ids = encode(renderChat(decision3Messages(state ?? "", m.rendered, codes)));
    if (effMaxLen && ids.length > effMaxLen) {
      throw new RangeError(
        `decision3: a question prompt has ${ids.length} tokens, over the maximum context length of ${effMaxLen} tokens; nothing is truncated`);
    }
    return ids;
  });
  const counts = metas.map((m) => m.keys.length);
  if (counts.some((n) => n > codes.length)) {
    throw new RangeError("decision3: a question has more options than answer codes");
  }

  const tRun = now();
  const allProbs = new Array(metas.length);
  for (let start = 0; start < metas.length; start += effBatch) {
    const stop = Math.min(start + effBatch, metas.length);
    const probs = await runDecision3Part(
      runtime, sequences.slice(start, stop), counts.slice(start, stop));
    probs.forEach((p, i) => { allProbs[start + i] = p; });
  }
  const runMs = now() - tRun;
  return {
    answers: decision3Answers({ probs: allProbs, questions: normalized }),
    truncated: false,
    length: sequences.reduce((n, s) => n + s.length, 0),
    prompts: sequences.map((ids) => decodeDecision3Ids(tok, ids)),
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createDecision3Decider(opts = {}) {
  const runtime = await openDecision3Runtime(opts);
  runtime.padId = runtime.tok.pad_token_id ?? 0;
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runDecision3Decide(runtime, state, questions)),
    async dispose() {
      try { await runtime.torso.release?.(); } catch (error) { reportOptionalFailure(error); }
      try { await runtime.readout.release?.(); } catch (error) { reportOptionalFailure(error); }
    },
  };
}
