import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import { fetchCachedBytes, fetchCachedJson } from "../fetch.mjs";
import {
  BEKKO_ATTENTION_BUDGET, BEKKO_DEFAULT_MODEL, BEKKO_DEFAULT_REVISION,
  BEKKO_DEFAULT_SUBDIR, BEKKO_VARIANTS,
} from "./constants.mjs";
import {
  bekkoAnswerFromLogits, collateBekkoDocs, renderBekkoContent, renderBekkoRequest,
  tokenizeBekkoRequest,
} from "./protocol.mjs";

function resolveBekkoVariant({ model, revision, variant }) {
  if (!variant) return { model, revision };
  const v = BEKKO_VARIANTS[variant];
  if (!v) throw new TypeError(`bekko: unknown variant "${variant}" (17m, 68m, 400m)`);
  return { model: v.model, revision: v.revision };
}

async function loadBekkoManifest({ manifestUrl, model, revision, subdir, fetchImpl }) {
  try {
    return await fetchCachedJson(
      manifestUrl ?? hfUrl(model, revision, subdir, "manifest.json"),
      { fetchImpl },
    );
  } catch (e) {
    throw new Error(`bekko: manifest fetch failed (${e?.message ?? e})`, { cause: e });
  }
}

async function loadBekkoTokenizer({
  tf, tokenizerModel, tokenizerRevision, model, revision, subdir, fetchImpl, report,
}) {
  if (tokenizerModel) {
    return tf.AutoTokenizer.from_pretrained(tokenizerModel, {
      revision: tokenizerRevision,
      progress_callback: report("tokenizer"),
    });
  }
  const tokUrl = hfUrl(model, revision, subdir, "tokenizer.json");
  let tokenizerJson;
  try {
    tokenizerJson = await fetchCachedJson(tokUrl, { fetchImpl });
  } catch (e) {
    throw new Error(`bekko: tokenizer fetch failed (${e?.message ?? e})`, { cause: e });
  }
  report("tokenizer")({ file: "tokenizer.json" });
  return new tf.PreTrainedTokenizer(tokenizerJson, {});
}

async function openBekkoSession({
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
      executionProviders: ["wasm"], graphOptimizationLevel: "all",
    });
    return { session, activeDevice: "wasm" };
  }
}

async function openBekkoRuntime(opts = {}) {
  const {
    model = BEKKO_DEFAULT_MODEL,
    revision = BEKKO_DEFAULT_REVISION,
    variant = null,
    subdir = BEKKO_DEFAULT_SUBDIR,
    manifestUrl = null,
    modelUrl = null,
    ort = null,
    transformers = null,
    fetchImpl = fetch,
    tokenizerModel = null,
    tokenizerRevision = null,
    wasmPaths = null,
    device = "auto",
    sessionFactory = null,
    onProgress = null,
    system = "",
    attentionBudget = BEKKO_ATTENTION_BUDGET,
    scope = globalThis,
  } = opts;
  const resolved = resolveBekkoVariant({ model, revision, variant });
  const ortMod = ort ?? (await import("onnxruntime-web"));
  const tf = transformers ?? (await import("@huggingface/transformers"));
  if (wasmPaths) {
    try { ortMod.env.wasm.wasmPaths = wasmPaths; } catch (error) { reportOptionalFailure(error); }
  }
  const resolvedDevice = device !== "auto"
    ? device
    : (scope?.navigator?.gpu ? "webgpu" : "wasm");
  const executionProviders = resolvedDevice === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];
  const report = (phase) => (p) =>
    onProgress?.({ phase, file: p?.file ?? null, loaded: p?.loaded ?? null, total: p?.total ?? null });

  const manifest = await loadBekkoManifest({
    manifestUrl, model: resolved.model, revision: resolved.revision,
    subdir, fetchImpl,
  });
  const tok = await loadBekkoTokenizer({
    tf, tokenizerModel, tokenizerRevision, model: resolved.model,
    revision: resolved.revision, subdir, fetchImpl, report,
  });
  const encode = (text) =>
    Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);
  const url = modelUrl
    ?? hfUrl(resolved.model, resolved.revision, subdir, manifest.model_file ?? "model.onnx");
  const createSession = sessionFactory
    ?? (async (u, sessionOpts) => {
      const modelBytes = await fetchCachedBytes(u, {
        fetchImpl, onProgress: (p) => onProgress?.(p), persist: true,
      });
      return ortMod.InferenceSession.create(modelBytes, sessionOpts);
    });
  const { session, activeDevice } = await openBekkoSession({
    createSession, url, executionProviders, resolvedDevice, onProgress,
  });

  const info = {
    family: "bekko",
    model: resolved.model,
    revision: resolved.revision,
    device: activeDevice,
    tasks: [...manifest.tasks],
    queryLength: manifest.query_length,
    documentLength: manifest.document_length,
  };
  return {
    ortMod, session, encode, info, manifest, system, attentionBudget,
    tasks: manifest.tasks,
  };
}

async function runBekkoQuestion(runtime, q, stateText) {
  const { ortMod, session, encode, manifest, system, attentionBudget, tasks } = runtime;
  const request = renderBekkoRequest(q, stateText);
  const column = tasks.indexOf(request.task);
  if (column < 0) throw new Error(`bekko: task ${request.task} absent from this model`);
  const tokens = tokenizeBekkoRequest(request, encode, manifest, system);
  const docLen = Math.max(...tokens.docIds.map((d) => d.length));
  const attentionPairs = docLen * (tokens.prefixIds.length + docLen);
  const batchSize = Math.max(1, Math.floor(attentionBudget / attentionPairs));
  const logits = [];
  let runMs = 0;
  for (let offset = 0; offset < tokens.docIds.length; offset += batchSize) {
    const docs = tokens.docIds.slice(offset, offset + batchSize);
    const feeds = collateBekkoDocs(tokens.prefixIds, docs, manifest, ortMod);
    const tRun = now();
    const out = await session.run(feeds);
    runMs += now() - tRun;
    const outLogits = out.logits ?? out[Object.keys(out)[0]];
    const T = tasks.length;
    if (outLogits.dims.length !== 2 || outLogits.dims[0] !== docs.length || outLogits.dims[1] !== T) {
      throw new Error("bekko: invalid model logits shape");
    }
    for (let r = 0; r < docs.length; r++) {
      logits.push(Number(outLogits.data[r * T + column]));
    }
  }
  return {
    answer: bekkoAnswerFromLogits({ logits, task: request.task, request }),
    truncated: tokens.truncated,
    length: tokens.prefixIds.length + tokens.docIds.reduce((a, d) => a + d.length, 0),
    prompt: {
      query: request.instruction,
      candidates: request.candidates.map((c) => c.text),
    },
    runMs,
  };
}

async function runBekkoDecide(runtime, state, questions) {
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const stateText = renderBekkoContent(state);
  const answers = [];
  const prompts = [];
  let truncated = false;
  let length = 0;
  let runMs = 0;
  for (const q of normalized) {
    const result = await runBekkoQuestion(runtime, q, stateText);
    answers.push(result.answer);
    prompts.push(result.prompt);
    truncated = truncated || result.truncated;
    length += result.length;
    runMs += result.runMs;
  }
  return {
    answers,
    truncated,
    length,
    prompts,
    timings: { totalMs: Math.round(now() - t0), runMs: Math.round(runMs) },
  };
}

export async function createBekkoDecider(opts = {}) {
  const runtime = await openBekkoRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runBekkoDecide(runtime, state, questions)),
    async dispose() {
      try { await runtime.session.release?.(); } catch (error) { reportOptionalFailure(error); }
    },
  };
}
