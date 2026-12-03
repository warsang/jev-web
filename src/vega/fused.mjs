import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue } from "../util.mjs";
import { buildVegaPrompt, renderVegaText, vegaOptionTexts, vegaQuestionDef } from "./prompt.mjs";
import { packVegaBatch, packVegaChunks } from "./batch.mjs";
import {
  vegaAnswers, vegaOptionLabels, vegaThermalFeatures, vegaThermalProbabilities,
} from "./answers.mjs";
import {
  VEGA_DEFAULT_MODEL, VEGA_DEFAULT_REVISION, VEGA_DEFAULT_THETA, VEGA_DEFAULTS,
  VEGA_ENGINE_FILE, VEGA_QTYPE, VEGA_TORSO_FILE,
} from "./constants.mjs";
import {
  applyWasmPaths, executionProvidersFor, loadOptionalConfig, openVegaSessions,
  releaseVegaSessions, resolveVegaDevice,
} from "./session.mjs";

function decodeVegaIds(tok, ids) {
  try {
    return tok.decode(Array.from(ids), { skip_special_tokens: false });
  } catch {
    return Array.from(ids).join(" ");
  }
}

async function openFusedRuntime({
  model = VEGA_DEFAULT_MODEL,
  revision = VEGA_DEFAULT_REVISION,
  torsoFile = VEGA_TORSO_FILE,
  engineFile = VEGA_ENGINE_FILE,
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
  scope = globalThis,
} = {}) {
  const ortMod = ort ?? (await import("onnxruntime-web"));
  const tf = transformers ?? (await import("@huggingface/transformers"));
  applyWasmPaths(ortMod, wasmPaths);
  const resolvedDevice = resolveVegaDevice(device, scope);
  const executionProviders = executionProvidersFor(resolvedDevice);
  const configUrl = hfUrl(calibrationModel ?? model,
    calibrationRevision ?? (calibrationModel ? "main" : revision),
    "vega_config.json");
  const config = await loadOptionalConfig(configUrl, fetchImpl);
  const configSource = config != null ? configUrl : null;
  const cfg = { ...VEGA_DEFAULTS, ...(config ?? {}) };
  const calibration = config?.calibration ?? {};
  const effRisk = risk ?? calibration.default_risk ?? cfg.default_risk ?? VEGA_DEFAULTS.risk;
  const cfgMaxLen = config?.max_len ?? cfg.maxLen;
  const effMaxLen = Number.isFinite(maxLen) && maxLen > 0 ? maxLen : cfgMaxLen;

  const tok = await tf.AutoTokenizer.from_pretrained(calibrationModel ?? model, {
    revision: calibrationRevision ?? (calibrationModel ? "main" : revision),
    progress_callback: () => {},
  });
  const encode = (text, addSpecial = false) =>
    Array.from(tok(text, { add_special_tokens: addSpecial }).input_ids.data, Number);

  const open = openVegaSessions({
    ortMod, fetchImpl, onProgress, sessionFactory,
    executionProviders, device: resolvedDevice,
  });
  const torso = await open(hfUrl(model, revision, torsoFile));
  const engine = await open(hfUrl(model, revision, engineFile));

  const info = {
    family: "vega",
    format: "fused",
    model,
    revision,
    device: resolvedDevice,
    maxLen: effMaxLen,
    alpha: String(alpha),
    risk: String(effRisk),
    calibrationSource: configSource,
    nSteps: cfg.n_steps ?? cfg.nSteps,
    config,
  };
  return {
    ortMod, tok, encode, torso, engine, cfg, calibration,
    effMaxLen, effRisk, alpha, info,
  };
}

function buildFusedItems({ qdefs, encode, stateText, effMaxLen, bosId, cfg }) {
  return qdefs.map((qdef) => {
    const { ids, spans, truncated } = buildVegaPrompt({
      encode, stateText, qdef, maxLen: effMaxLen,
      bosId,
      queryFirstMaxState: cfg.query_first_max_state ?? cfg.queryFirstMaxState,
      optMaxTokens: cfg.opt_max_tokens ?? cfg.optMaxTokens,
      insMaxTokens: 256,
    });
    return { ids, spans, qtype: VEGA_QTYPE[qdef.t], options: vegaOptionTexts(qdef), truncated };
  });
}

function unpackFusedPooled(pooled, batch) {
  const pd = pooled.dims;
  const d = pd[3];
  const Lc = pd[1];
  const rowsTotal = pd[2];
  const C = rowsTotal - batch.nseg;
  const pv = pooled.data;
  const feats = new Float32Array(batch.n * Lc * 3 * d);
  const opts = new Float32Array(batch.n * batch.K * d);
  const chunks = new Float32Array(batch.n * C * d);
  for (let b = 0; b < batch.n; b++) {
    for (let l = 0; l < Lc; l++) {
      for (let s = 0; s < 3; s++) {
        const src = ((b * Lc + l) * rowsTotal + s) * d;
        feats.set(pv.subarray(src, src + d), ((b * Lc + l) * 3 + s) * d);
      }
    }
    for (let k = 0; k < batch.K; k++) {
      const src = ((b * Lc + Lc - 1) * rowsTotal + 3 + k) * d;
      opts.set(pv.subarray(src, src + d), (b * batch.K + k) * d);
    }
    for (let c = 0; c < C; c++) {
      const src = ((b * Lc + Lc - 1) * rowsTotal + batch.nseg + c) * d;
      chunks.set(pv.subarray(src, src + d), (b * C + c) * d);
    }
  }
  return { feats, opts, chunks, C, d, Lc };
}

async function runFusedEngine({ engine, ortMod, batch, chunkMask, pooled }) {
  const int64 = (arr, dims) => new ortMod.Tensor("int64", arr, dims);
  const f32 = (arr, dims) => new ortMod.Tensor("float32", arr, dims);
  const bool = (arr, dims) => new ortMod.Tensor("bool", arr, dims);
  const engineOut = await engine.run({
    feats: f32(pooled.feats, [batch.n, pooled.Lc, 3, pooled.d]),
    opts: f32(pooled.opts, [batch.n, batch.K, pooled.d]),
    opt_mask: bool(batch.optMask, [batch.n, batch.K]),
    qtype: int64(batch.qtypes, [batch.n]),
    chunks: f32(pooled.chunks, [batch.n, pooled.C, pooled.d]),
    chunk_mask: bool(chunkMask, [batch.n, pooled.C]),
  });
  return {
    logits: engineOut.logits.data,
    kinetic: engineOut.kinetic.data,
    nearest: engineOut.nearest.data,
    stepsUsed: Array.from(engineOut.steps_used.data, Number),
  };
}

function fusedAnswers({ batch, items, normalized, cfg, calibration, engineOut, alpha, effRisk }) {
  const nOpts = items.map((it) => it.options.length);
  const phys = vegaThermalFeatures({
    kinetic: engineOut.kinetic,
    nearest: engineOut.nearest,
    stepsUsed: engineOut.stepsUsed,
    nOpts,
    maxSteps: cfg.n_steps ?? cfg.nSteps,
  });
  const probs = vegaThermalProbabilities({
    logits: engineOut.logits,
    rowWidth: batch.K,
    qtypes: batch.qtypes,
    phys: phys.flat(),
    nOpts,
    theta: calibration.theta ?? VEGA_DEFAULT_THETA,
  });
  return vegaAnswers({
    probs,
    qtypes: batch.qtypes,
    labels: vegaOptionLabels(normalized),
    physics: { nearest: engineOut.nearest, stepsUsed: engineOut.stepsUsed },
    rawLogits: engineOut.logits,
    rowWidth: batch.K,
    calibration,
    alpha,
    risk: effRisk,
  });
}

async function runFusedDecide(runtime, state, questions) {
  const {
    tok, encode, torso, engine, ortMod, cfg, calibration, effMaxLen, effRisk, alpha,
  } = runtime;
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const qdefs = normalized.map(vegaQuestionDef);
  const stateText = renderVegaText(state);
  const bosId = tok.bos_token_id ?? null;
  const items = buildFusedItems({ qdefs, encode, stateText, effMaxLen, bosId, cfg });
  const batch = packVegaBatch(items, { chunks: cfg.memory_chunks ?? cfg.memoryChunks });
  const chunkMask = packVegaChunks(batch.pool, items, batch.L, {
    chunks: cfg.memory_chunks ?? cfg.memoryChunks,
    chunkMinTokens: cfg.memory_min_tokens ?? cfg.memoryMinTokens,
    chunkTokens: cfg.memory_chunk_tokens ?? cfg.memoryChunkTokens,
    nseg: batch.nseg,
  });

  const tRun = now();
  const torsoOut = await torso.run({
    input_ids: new ortMod.Tensor("int64", batch.inputIds, [batch.n, batch.L]),
    attention_mask: new ortMod.Tensor("int64", batch.attention, [batch.n, batch.L]),
    pool: new ortMod.Tensor("float32", batch.pool, batch.poolDims),
  });
  const pooledTensor = torsoOut.pooled ?? torsoOut[Object.keys(torsoOut)[0]];
  const pooled = unpackFusedPooled(pooledTensor, batch);
  const engineOut = await runFusedEngine({ engine, ortMod, batch, chunkMask, pooled });
  const runMs = now() - tRun;
  const answers = fusedAnswers({
    batch, items, normalized, cfg, calibration, engineOut, alpha, effRisk,
  });
  return {
    answers,
    truncated: items.some((it) => it.truncated),
    length: Number(batch.attention.reduce((a, v) => a + v, 0n)),
    prompts: items.map((it) => decodeVegaIds(tok, it.ids)),
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createVegaFusedDecider(opts = {}) {
  const runtime = await openFusedRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runFusedDecide(runtime, state, questions)),
    async dispose() {
      await releaseVegaSessions(runtime.torso, runtime.engine);
    },
  };
}
