import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchCachedJson, fetchOnnxExternalData,
} from "../fetch.mjs";
import {
  GEMMA_ROUTER_BATCH_SIZE, GEMMA_ROUTER_CONFIG_FILE, GEMMA_ROUTER_DEFAULTS,
  GEMMA_ROUTER_DEFAULT_MODEL, GEMMA_ROUTER_DEFAULT_REVISION,
  GEMMA_ROUTER_ENCODER_FILE, GEMMA_ROUTER_HEAD_FILE, GEMMA_ROUTER_MAX_OPTIONS,
} from "./constants.mjs";
import {
  buildGemmaRouterTexts, gemmaRouterAnswers, gemmaRouterApplyNullGate,
  gemmaRouterLogits, gemmaRouterProbabilities, gemmaRouterSims,
} from "./protocol.mjs";

function positiveNumber(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? n : fallback;
}

function finiteNumber(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function normalizeRouterConfig(config) {
  const source = config && typeof config === "object" ? config : {};
  return {
    embedDim: Math.floor(positiveNumber(source.embed_dim, GEMMA_ROUTER_DEFAULTS.embedDim)),
    maxLen: Math.floor(positiveNumber(source.max_seq_length, GEMMA_ROUTER_DEFAULTS.maxLen)),
    temperature: positiveNumber(
      source.decision_temperature ?? source.temperature,
      GEMMA_ROUTER_DEFAULTS.temperature),
    nullThreshold: finiteNumber(source.null_threshold, GEMMA_ROUTER_DEFAULTS.nullThreshold),
    marginThreshold: finiteNumber(source.margin_threshold, GEMMA_ROUTER_DEFAULTS.marginThreshold),
  };
}

async function loadRouterConfig(url, fetchImpl) {
  try {
    return await fetchCachedJson(url, { fetchImpl, nullOn404: true });
  } catch (error) {
    reportOptionalFailure(error);
    return null;
  }
}

function makeTokenizer(tokenizer, maxLen) {
  const encode = (text) => {
    const encoded = tokenizer(text, { add_special_tokens: true, truncation: false });
    const ids = Array.from(encoded.input_ids.data, Number);
    if (ids.length > maxLen) {
      throw new RangeError(
        `gemma-router: an input of ${ids.length} tokens exceeds the ${maxLen}-token context limit (no truncation)`);
    }
    return ids;
  };
  const padId = Number.isFinite(Number(tokenizer.pad_token_id))
    ? Number(tokenizer.pad_token_id)
    : 0;
  return { encode, padId };
}

async function openRouterSessions({
  createSession, encoderUrl, headUrl, executionProviders, resolvedDevice, onProgress,
}) {
  const load = async (providers) => {
    const sessionOptions = { executionProviders: providers, graphOptimizationLevel: "all" };
    const encoder = await createSession(encoderUrl, sessionOptions);
    const head = await createSession(headUrl, sessionOptions);
    return { encoder, head };
  };
  try {
    const pair = await load(executionProviders);
    return { ...pair, activeDevice: resolvedDevice };
  } catch (e) {
    if (resolvedDevice !== "webgpu") throw e;
    onProgress?.({ phase: `webgpu unavailable (${e?.message ?? e}) — retrying on wasm` });
    const pair = await load(["wasm"]);
    return { ...pair, activeDevice: "wasm" };
  }
}

async function openGemmaRouterRuntime(opts = {}) {
  const {
    model = GEMMA_ROUTER_DEFAULT_MODEL,
    revision = GEMMA_ROUTER_DEFAULT_REVISION,
    encoderFile = GEMMA_ROUTER_ENCODER_FILE,
    headFile = GEMMA_ROUTER_HEAD_FILE,
    configFile = GEMMA_ROUTER_CONFIG_FILE,
    ort = null,
    transformers = null,
    fetchImpl = fetch,
    wasmPaths = null,
    device = "auto",
    sessionFactory = null,
    onProgress = null,
    batchSize = GEMMA_ROUTER_BATCH_SIZE,
    maxLen = null,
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

  const configUrl = hfUrl(model, revision, configFile);
  const config = await loadRouterConfig(configUrl, fetchImpl);
  const cfg = normalizeRouterConfig(config);
  const effMaxLen = Math.floor(positiveNumber(maxLen, cfg.maxLen));
  const effBatchSize = Math.floor(positiveNumber(batchSize, GEMMA_ROUTER_BATCH_SIZE));

  const tokenizer = await tf.AutoTokenizer.from_pretrained(model, {
    revision,
    progress_callback: () => {},
  });
  const { encode, padId } = makeTokenizer(tokenizer, effMaxLen);

  const encoderUrl = hfUrl(model, revision, encoderFile);
  const headUrl = hfUrl(model, revision, headFile);
  const createSession = sessionFactory
    ?? (async (url, sessionOptions) => {
      const bytes = await fetchCachedBytes(url, {
        fetchImpl, onProgress: (p) => onProgress?.(p), persist: true,
      });
      const external = await fetchOnnxExternalData(url, {
        fetchImpl, onProgress: (p) => onProgress?.(p),
      });
      const options = external
        ? { ...sessionOptions, externalData: [external] }
        : sessionOptions;
      return ortMod.InferenceSession.create(bytes, options);
    });
  const { encoder, head, activeDevice } = await openRouterSessions({
    createSession, encoderUrl, headUrl, executionProviders, resolvedDevice, onProgress,
  });

  const info = {
    family: "gemma-router",
    model,
    revision,
    encoderFile,
    headFile,
    device: activeDevice,
    maxLen: effMaxLen,
    temperature: cfg.temperature,
    nullThreshold: cfg.nullThreshold,
    configSource: config != null ? configUrl : null,
  };
  return {
    ortMod, encoder, head, encode, padId, info,
    embedDim: cfg.embedDim,
    maxLen: effMaxLen,
    temperature: cfg.temperature,
    nullThreshold: cfg.nullThreshold,
    batchSize: effBatchSize,
  };
}

function uniqueTexts(texts) {
  const seen = new Set();
  const unique = [];
  for (const text of texts) {
    if (seen.has(text)) continue;
    seen.add(text);
    unique.push(text);
  }
  return unique;
}

async function encodeEmbeddings(runtime, texts, idMap) {
  const {
    ortMod, encoder, embedDim, batchSize, padId,
  } = runtime;
  const embeddings = new Map();
  const unique = uniqueTexts(texts);
  for (let offset = 0; offset < unique.length; offset += batchSize) {
    const batch = unique.slice(offset, offset + batchSize);
    const rows = batch.map((text) => idMap.get(text));
    const width = Math.max(...rows.map((row) => row.length));
    const batchLength = batch.length;
    const ids = new Array(batchLength * width).fill(padId);
    const mask = new Array(batchLength * width).fill(0);
    rows.forEach((row, r) => {
      for (let t = 0; t < row.length; t++) {
        ids[r * width + t] = row[t];
        mask[r * width + t] = 1;
      }
    });
    const out = await encoder.run({
      input_ids: new ortMod.Tensor(
        "int64", BigInt64Array.from(ids, BigInt), [batchLength, width]),
      attention_mask: new ortMod.Tensor(
        "int64", BigInt64Array.from(mask, BigInt), [batchLength, width]),
    });
    const embeddingsOut = out.embeddings ?? out[Object.keys(out)[0]];
    const dims = embeddingsOut?.dims ?? [];
    if (dims.length !== 2 || dims[0] !== batchLength || dims[1] !== embedDim) {
      throw new Error(
        `gemma-router: invalid encoder embeddings shape [${dims}] for batch ${batchLength}`);
    }
    for (let r = 0; r < batchLength; r++) {
      embeddings.set(batch[r], Float64Array.from(
        embeddingsOut.data.subarray(r * embedDim, (r + 1) * embedDim)));
    }
  }
  return embeddings;
}

async function runRouterHead(runtime, queryEmbedding, optionEmbeddings) {
  const {
    ortMod, head, embedDim,
  } = runtime;
  const optionCount = optionEmbeddings.length;
  const optionData = new Float32Array(optionCount * embedDim);
  optionEmbeddings.forEach((embedding, i) => optionData.set(embedding, i * embedDim));
  const out = await head.run({
    query_emb: new ortMod.Tensor(
      "float32", Float32Array.from(queryEmbedding), [1, embedDim]),
    option_embs: new ortMod.Tensor(
      "float32", optionData, [1, optionCount, embedDim]),
  });
  const choice = out.choice_logits ?? out.logits ?? out[Object.keys(out)[0]];
  const dims = choice?.dims ?? [];
  if (dims.length !== 2 || dims[0] !== 1 || dims[1] !== optionCount) {
    throw new Error(
      `gemma-router: invalid head choice_logits shape [${dims}] for K=${optionCount}`);
  }
  const nullProbability = out.null_probability;
  if (!nullProbability?.data || nullProbability.data.length < 1) {
    throw new Error("gemma-router: head did not return null_probability");
  }
  return {
    choiceLogits: Array.from(choice.data, Number),
    nullProbability: Number(nullProbability.data[0]),
  };
}

async function runGemmaRouterDecide(runtime, state, questions) {
  const {
    encode, temperature, nullThreshold,
  } = runtime;
  const started = now();
  const normalized = normalizeQuestions(questions);
  const built = buildGemmaRouterTexts(state, normalized);

  const idMap = new Map();
  const texts = [];
  let length = 0;
  for (const item of built) {
    const itemTexts = [item.queryText, ...item.optionTexts];
    for (const text of itemTexts) {
      if (!idMap.has(text)) idMap.set(text, encode(text));
      texts.push(text);
    }
    length += idMap.get(item.queryText).length;
    for (const text of item.optionTexts) length += idMap.get(text).length;
  }

  const encoderStarted = now();
  const embeddings = await encodeEmbeddings(runtime, texts, idMap);
  const encoderMs = now() - encoderStarted;

  const keys = [];
  const probabilities = [];
  const nullProbabilities = [];
  const prompts = [];
  const headStarted = now();
  for (const item of built) {
    const queryEmbedding = embeddings.get(item.queryText);
    const optionEmbeddings = item.optionTexts.map((text) => embeddings.get(text));
    const sims = gemmaRouterSims(queryEmbedding, optionEmbeddings);
    const optionCount = optionEmbeddings.length;
    const headResult = optionCount <= GEMMA_ROUTER_MAX_OPTIONS
      ? await runRouterHead(runtime, queryEmbedding, optionEmbeddings)
      : null;
    const logits = gemmaRouterLogits({
      sims,
      headChoiceLogits: headResult?.choiceLogits ?? null,
      temperature,
    });
    const gatedLogits = gemmaRouterApplyNullGate({
      keys: item.keys,
      descriptions: item.descriptions,
      sims,
      logits,
      temperature,
      nullThreshold,
    });
    keys.push(item.keys);
    probabilities.push(gemmaRouterProbabilities(gatedLogits));
    nullProbabilities.push(headResult?.nullProbability ?? null);
    prompts.push(item.queryText);
  }
  const headMs = now() - headStarted;

  return {
    answers: gemmaRouterAnswers({
      questions: normalized, keys, probabilities, nullProbabilities,
    }),
    truncated: false,
    length,
    prompts,
    timings: {
      totalMs: Math.round(now() - started),
      encoderMs: Math.round(encoderMs),
      headMs: Math.round(headMs),
      runMs: Math.round(encoderMs + headMs),
    },
  };
}

export async function createGemmaRouterDecider(opts = {}) {
  const runtime = await openGemmaRouterRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runGemmaRouterDecide(runtime, state, questions)),
    async dispose() {
      try { await runtime.encoder.release?.(); } catch (error) { reportOptionalFailure(error); }
      try { await runtime.head.release?.(); } catch (error) { reportOptionalFailure(error); }
    },
  };
}
