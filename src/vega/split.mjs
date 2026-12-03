import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue } from "../util.mjs";
import { fetchCachedJson, HttpError } from "../fetch.mjs";
import { buildVegaPrompt, renderVegaText, vegaOptionTexts, vegaQuestionDef } from "./prompt.mjs";
import {
  emptyVegaPast, poolVegaHidden, vegaRoute, vegaTextPositions,
} from "./perception.mjs";
import {
  vegaAnswers, vegaOptionLabels, vegaThermalFeatures, vegaThermalProbabilities,
} from "./answers.mjs";
import {
  VEGA_DEFAULTS, VEGA_DEFAULT_THETA, VEGA_Q8_DECODER_FILE, VEGA_Q8_EMBED_FILE,
  VEGA_Q8_ENGINE_FILE, VEGA_QTYPE,
} from "./constants.mjs";
import {
  applyWasmPaths, executionProvidersFor, loadOptionalConfig, openVegaSessions,
  releaseVegaSessions,
} from "./session.mjs";

function splitDecode(tok, ids) {
  try {
    return tok.decode(Array.from(ids), { skip_special_tokens: false });
  } catch {
    return Array.from(ids).join(" ");
  }
}

function splitEncode(tok) {
  return (text, addSpecial = false) => {
    if (typeof tok.encode === "function") {
      const ids = tok.encode(text, { add_special_tokens: addSpecial });
      return Array.isArray(ids) ? ids : Array.from(ids?.input_ids?.data ?? ids, Number);
    }
    return Array.from(tok(text, { add_special_tokens: addSpecial }).input_ids.data, Number);
  };
}

async function loadSplitTokenizer({ tf, configRepo, configRevision, basePath, fetchImpl }) {
  const fetchJson = async (file) => {
    const url = hfUrl(configRepo, configRevision, `${basePath}${file}`);
    try {
      return await fetchCachedJson(url, { fetchImpl });
    } catch (e) {
      if (e instanceof HttpError) {
        throw new Error(
          `vega: ${url} not found (HTTP ${e.status ?? "no response"})`,
          { cause: e },
        );
      }
      throw e;
    }
  };
  if (typeof tf.PreTrainedTokenizer === "function") {
    const [tokenizerJson, tokenizerConfig] = await Promise.all([
      fetchJson("tokenizer.json"), fetchJson("tokenizer_config.json"),
    ]);
    return new tf.PreTrainedTokenizer(tokenizerJson, tokenizerConfig);
  }
  return tf.AutoTokenizer.from_pretrained(configRepo, { revision: configRevision });
}

async function openSplitRuntime({
  embedFile = VEGA_Q8_EMBED_FILE,
  decoderFile = VEGA_Q8_DECODER_FILE,
  engineFile = VEGA_Q8_ENGINE_FILE,
  calibrationModel = null,
  calibrationRevision = null,
  ort = null,
  transformers = null,
  fetchImpl = fetch,
  wasmPaths = null,
  device = "auto",
  sessionFactory = null,
  onProgress = null,
  maxLen = null,
  alpha = VEGA_DEFAULTS.alpha,
  risk = null,
} = {}, { model, revision, subfolder }) {
  const ortMod = ort ?? (await import("onnxruntime-web"));
  const tf = transformers ?? (await import("@huggingface/transformers"));
  applyWasmPaths(ortMod, wasmPaths);
  const resolvedDevice = device !== "auto" ? device : "wasm";
  const executionProviders = executionProvidersFor(resolvedDevice);

  const basePath = subfolder ? `${subfolder}/` : "";
  const configRepo = calibrationModel ?? model;
  const configRevision = calibrationRevision ?? (calibrationModel ? "main" : revision);
  const configUrl = hfUrl(configRepo, configRevision, `${basePath}vega_web.json`);
  const config = await loadOptionalConfig(configUrl, fetchImpl);
  const configSource = config != null ? configUrl : null;
  const cfg = { ...VEGA_DEFAULTS, ...(config ?? {}) };
  const calibration = config?.calibration ?? {};
  const adapters = Array.isArray(config?.adapters) ? config.adapters : [];
  const effRisk = risk ?? calibration.default_risk ?? cfg.default_risk ?? VEGA_DEFAULTS.risk;
  const cfgMaxLen = config?.max_len ?? cfg.maxLen;
  const effMaxLen = Number.isFinite(maxLen) && maxLen > 0 ? maxLen : cfgMaxLen;

  const tok = await loadSplitTokenizer({
    tf, configRepo, configRevision, basePath, fetchImpl,
  });
  const encode = splitEncode(tok);
  const decode = (ids) => splitDecode(tok, ids);

  const open = openVegaSessions({
    ortMod, fetchImpl, onProgress, sessionFactory, executionProviders,
    device: resolvedDevice,
  });
  const embed = await open(hfUrl(model, revision, `${basePath}${embedFile}`));
  const decoder = await open(hfUrl(model, revision, `${basePath}${decoderFile}`));
  const engine = await open(hfUrl(model, revision, `${basePath}${engineFile}`));
  const past = emptyVegaPast(decoder, ortMod.Tensor);

  const info = {
    family: "vega",
    format: "split",
    model,
    revision,
    subfolder: subfolder ?? null,
    device: resolvedDevice,
    maxLen: effMaxLen,
    alpha: String(alpha),
    risk: String(effRisk),
    calibrationSource: configSource,
    nSteps: cfg.n_steps ?? cfg.nSteps,
    adapters: adapters.map((a) => a.name),
    config,
  };
  return {
    ortMod, tok, encode, decode, embed, decoder, engine, past, cfg, calibration, adapters,
    effMaxLen, effRisk, alpha, info,
  };
}

function buildSplitItems({ qdefs, encode, stateText, effMaxLen, cfg }) {
  return qdefs.map((qdef) => {
    const { ids, spans, truncated } = buildVegaPrompt({
      encode, stateText, qdef, maxLen: effMaxLen,
      bosId: null,
      queryFirstMaxState: cfg.query_first_max_state ?? cfg.queryFirstMaxState,
      optMaxTokens: cfg.opt_max_tokens ?? cfg.optMaxTokens,
      insMaxTokens: 256,
      truncateState: false,
    });
    return { ids, spans, qtype: VEGA_QTYPE[qdef.t], options: vegaOptionTexts(qdef), truncated };
  });
}

async function runSplitQuestion(it, runtime) {
  const {
    embed, decoder, engine, past, ortMod, cfg, decode,
  } = runtime;
  const int64 = (arr, dims) => new ortMod.Tensor("int64", arr, dims);
  const f32 = (arr, dims) => new ortMod.Tensor("float32", arr, dims);
  const bool = (arr, dims) => new ortMod.Tensor("bool", arr, dims);
  const C = Number(cfg.memory_chunks ?? VEGA_DEFAULTS.memoryChunks);
  const chunkMinTokens = cfg.memory_min_tokens ?? VEGA_DEFAULTS.memoryMinTokens;
  const chunkTokens = cfg.memory_chunk_tokens ?? VEGA_DEFAULTS.memoryChunkTokens;

  const L = it.ids.length;
  const embedOut = await embed.run({
    input_ids: int64(BigInt64Array.from(it.ids, BigInt), [1, L]),
  });
  const embeds = embedOut.inputs_embeds.data;
  const d = embeds.length / L;
  const decOut = await decoder.run({
    ...past,
    inputs_embeds: f32(embeds, [1, L, d]),
    attention_mask: int64(new BigInt64Array(L).fill(1n), [1, L]),
    position_ids: int64(vegaTextPositions(L), [3, 1, L]),
  });
  const pooled = poolVegaHidden({
    h13: decOut.h13.data, h19: decOut.h19.data, spans: it.spans, d,
    chunks: C, chunkMinTokens, chunkTokens,
  });
  const K = it.options.length;
  const eng = await engine.run({
    feats: f32(pooled.feats, [1, 2, 3, d]),
    opts: f32(pooled.opts, [1, K, 1, d]),
    opt_mask: bool(new Uint8Array(K).fill(1), [1, K]),
    qtype: int64([BigInt(it.qtype)], [1]),
    chunks: f32(pooled.chunks, [1, C, d]),
    chunk_mask: bool(pooled.cmask, [1, C]),
  });
  return {
    prompt: decode(it.ids),
    row: {
      qtype: it.qtype,
      K,
      logits: Array.from(eng.logits.data).slice(0, K),
      kinetic: eng.kinetic.data[0],
      nearest: eng.nearest.data[0],
      stepsUsed: Number(eng.steps_used.data[0]),
      gates: Array.from(eng.gates.data),
    },
  };
}

function splitProbabilities({ rows, cfg, calibration, adapters }) {
  const nOpts = rows.map((r) => r.K);
  const rowWidth = Math.max(...nOpts);
  const logits = new Float32Array(rows.length * rowWidth);
  rows.forEach((r, b) => logits.set(r.logits, b * rowWidth));
  const phys = vegaThermalFeatures({
    kinetic: rows.map((r) => r.kinetic),
    nearest: rows.map((r) => r.nearest),
    stepsUsed: rows.map((r) => r.stepsUsed),
    nOpts,
    maxSteps: cfg.n_steps ?? cfg.nSteps,
  });
  const gateThreshold = adapters[0]?.gate_threshold ?? 0.5;
  const gates = rows.map((r) => r.gates);
  const routes = gates.map((g) => vegaRoute(g, gateThreshold));
  const calibrations = routes.map(
    (rt) => (rt >= 0 ? adapters[rt]?.calibration : null) ?? calibration);
  const thetaByRow = calibrations.map(
    (cal, b) => cal?.theta?.[rows[b].qtype] ?? VEGA_DEFAULT_THETA[rows[b].qtype]);
  const probs = vegaThermalProbabilities({
    logits, rowWidth, qtypes: rows.map((r) => r.qtype),
    phys: phys.flat(), nOpts, thetaByRow,
  });
  return { probs, rowWidth, logits, gates, routes, calibrations };
}

async function runSplitDecide(runtime, state, questions) {
  const { cfg, calibration, adapters, effMaxLen, effRisk, alpha, encode } = runtime;
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const qdefs = normalized.map(vegaQuestionDef);
  const stateText = renderVegaText(state);
  const items = buildSplitItems({ qdefs, encode, stateText, effMaxLen, cfg });

  const tRun = now();
  const rows = [];
  const prompts = [];
  for (const it of items) {
    const { row, prompt } = await runSplitQuestion(it, runtime);
    rows.push(row);
    prompts.push(prompt);
  }

  const { probs, rowWidth, logits, gates, routes, calibrations } = splitProbabilities({
    rows, cfg, calibration, adapters,
  });
  const runMs = now() - tRun;
  const answers = vegaAnswers({
    probs,
    qtypes: rows.map((r) => r.qtype),
    labels: vegaOptionLabels(normalized),
    physics: {
      nearest: rows.map((r) => r.nearest),
      stepsUsed: rows.map((r) => r.stepsUsed),
    },
    rawLogits: logits,
    rowWidth,
    calibration,
    calibrations,
    alpha,
    risk: effRisk,
    adapterNames: adapters.map((a) => a.name),
    gates,
    routes,
  });
  return {
    answers,
    truncated: items.some((it) => it.truncated),
    length: items.reduce((n, it) => n + it.ids.length, 0),
    prompts,
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createVegaSplitDecider(opts = {}, resolved) {
  const runtime = await openSplitRuntime(opts, resolved);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runSplitDecide(runtime, state, questions)),
    async dispose() {
      await releaseVegaSessions(runtime.embed, runtime.decoder, runtime.engine);
    },
  };
}
