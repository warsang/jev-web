import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchCachedJson, fetchOnnxExternalData,
} from "../fetch.mjs";
import {
  DECISION2_DEFAULT_FILE, DECISION2_DEFAULT_MODEL, DECISION2_DEFAULT_REVISION,
  DECISION2_MAX_INPUT_TOKENS, DECISION2_VARIANTS,
} from "./constants.mjs";
import {
  buildDecision2Segments, decision2AnswerFromLogits, renderDecision2Content,
  renderDecision2Options, tokenizeDecision2Segments,
} from "./protocol.mjs";

function resolveDecision2Variant({ model, revision, variant, maxLength }) {
  if (!variant) return { model, revision, maxLength };
  const v = DECISION2_VARIANTS[variant];
  if (!v) throw new TypeError(`decision2: unknown variant "${variant}" (kai, eos, sol)`);
  return { model: v.model, revision: v.revision, maxLength: v.maxLength };
}

async function loadDecision2Config({ configUrl, model, revision, fetchImpl }) {
  try {
    return await fetchCachedJson(
      configUrl ?? hfUrl(model, revision, "config.json"), { fetchImpl });
  } catch (e) {
    throw new Error(`decision2: config fetch failed (${e?.message ?? e})`, { cause: e });
  }
}

async function openDecision2Session({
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

async function openDecision2Runtime(opts = {}) {
  const {
    model = DECISION2_DEFAULT_MODEL,
    revision = DECISION2_DEFAULT_REVISION,
    variant = null,
    file = DECISION2_DEFAULT_FILE,
    configUrl = null,
    ort = null,
    transformers = null,
    fetchImpl = fetch,
    wasmPaths = null,
    device = "auto",
    sessionFactory = null,
    onProgress = null,
    maxLength = DECISION2_MAX_INPUT_TOKENS,
    scope = globalThis,
  } = opts;
  const resolved = resolveDecision2Variant({ model, revision, variant, maxLength });
  const ortMod = ort ?? (await import("onnxruntime-web"));
  const tf = transformers ?? (await import("@huggingface/transformers"));
  if (wasmPaths) {
    try { ortMod.env.wasm.wasmPaths = wasmPaths; } catch (error) { reportOptionalFailure(error); }
  }
  const resolvedDevice = device !== "auto"
    ? device
    : (scope?.navigator?.gpu ? "webgpu" : "wasm");
  const executionProviders = resolvedDevice === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];

  const config = await loadDecision2Config({
    configUrl, model: resolved.model, revision: resolved.revision, fetchImpl,
  });
  const scoreBias = config?.decision2?.score_bias ?? {};
  const tok = await tf.AutoTokenizer.from_pretrained(resolved.model, {
    revision: resolved.revision,
    progress_callback: (p) => onProgress?.({ phase: "tokenizer", ...p }),
  });
  const encode = (text) =>
    Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);
  const url = hfUrl(resolved.model, resolved.revision, file);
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
  const { session, activeDevice } = await openDecision2Session({
    createSession, url, executionProviders, resolvedDevice, onProgress,
  });
  const info = {
    family: "decision2",
    model: resolved.model, revision: resolved.revision, device: activeDevice,
    maxLength: resolved.maxLength,
  };
  return { ortMod, session, encode, scoreBias, info, maxLength: resolved.maxLength };
}

function buildDecision2Batch({ normalized, stateText, encode, maxLength }) {
  const B = normalized.length;
  const K = Math.max(...normalized.map((q) => renderDecision2Options(q).length));
  const allIds = [];
  const answerPos = [];
  const optionPos = [];
  const metas = [];
  let length = 0;
  for (const q of normalized) {
    const { segments, optionEnds, keys } = buildDecision2Segments(q, stateText);
    const { ids, optionPos: oPos, answerPos: aPos } =
      tokenizeDecision2Segments(segments, optionEnds, encode, maxLength);
    allIds.push(ids);
    answerPos.push(aPos);
    const padded = [...oPos];
    while (padded.length < K) padded.push(0);
    optionPos.push(padded);
    metas.push({ question: q, keys });
    length += ids.length;
  }
  return { B, K, allIds, answerPos, optionPos, metas, length };
}

function decision2Feeds({ ortMod, B, K, L, allIds, answerPos, optionPos }) {
  const inputIds = new BigInt64Array(B * L);
  const attentionMask = new BigInt64Array(B * L);
  for (let b = 0; b < B; b++) {
    allIds[b].forEach((id, i) => {
      inputIds[b * L + i] = BigInt(id);
      attentionMask[b * L + i] = 1n;
    });
  }
  return {
    input_ids: new ortMod.Tensor("int64", inputIds, [B, L]),
    attention_mask: new ortMod.Tensor("int64", attentionMask, [B, L]),
    answer_pos: new ortMod.Tensor("int64", BigInt64Array.from(answerPos.map(BigInt)), [B]),
    option_pos: new ortMod.Tensor(
      "int64",
      BigInt64Array.from(optionPos.flat().map(BigInt)),
      [B, K]),
  };
}

async function runDecision2Decide(runtime, state, questions) {
  const { ortMod, session, encode, scoreBias, maxLength } = runtime;
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const stateText = renderDecision2Content(state);
  const batch = buildDecision2Batch({ normalized, stateText, encode, maxLength });
  const L = Math.max(...batch.allIds.map((r) => r.length));
  const feeds = decision2Feeds({
    ortMod, B: batch.B, K: batch.K, L,
    allIds: batch.allIds, answerPos: batch.answerPos, optionPos: batch.optionPos,
  });
  const tRun = now();
  const out = await session.run(feeds);
  const runMs = now() - tRun;
  const logits = out.logits ?? out[Object.keys(out)[0]];
  if (logits.dims.length !== 2 || logits.dims[0] !== batch.B || logits.dims[1] !== batch.K) {
    throw new Error(
      `decision2: invalid logits shape [${logits.dims}] for batch ${batch.B}x${batch.K}`);
  }
  const answers = batch.metas.map(({ question, keys }, b) => {
    const row = Array.from(
      { length: keys.length },
      (_, k) => Number(logits.data[b * batch.K + k]));
    return decision2AnswerFromLogits({ logits: row, question, keys, scoreBias });
  });
  return {
    answers,
    truncated: false,
    length: batch.length,
    prompts: batch.metas.map(({ question, keys }) => ({
      question: question.instructions, keys,
    })),
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createDecision2Decider(opts = {}) {
  const runtime = await openDecision2Runtime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runDecision2Decide(runtime, state, questions)),
    async dispose() {
      try { await runtime.session.release?.(); } catch (error) { reportOptionalFailure(error); }
    },
  };
}
