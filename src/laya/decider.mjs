import { normalizeQuestions } from "../questions.mjs";
import { now, hfUrl, createSerialQueue, reportOptionalFailure } from "../util.mjs";
import {
  fetchCachedBytes, fetchOnnxExternalData,
} from "../fetch.mjs";
import {
  LAYA_DEFAULT_HEAD_MAX_LEN, LAYA_DEFAULT_MAX_LEN, LAYA_DEFAULT_MAX_PREFIXES,
  LAYA_DEFAULT_MODEL, LAYA_DEFAULT_REVISION, LAYA_DEFAULT_SUBFOLDER,
  LAYA_DEFAULT_TEMPERATURES, LAYA_DEFAULT_TEMPERATURES_BY_OPTIONS, clampTemperature,
} from "./constants.mjs";
import {
  buildLayaSequence, collateLayaItems, layaAnswersFromLogits,
} from "./protocol.mjs";
import { layaTokenizerAdapter, loadLayaTokenizer } from "./tokenizer.mjs";

async function loadLayaRuntimeTokenizer({
  tf, model, revision, subfolder, tokenizerModel, tokenizerSubfolder,
  fetchImpl, onProgress, report,
}) {
  if (tokenizerModel) {
    const tokSubfolder = tokenizerSubfolder === null
      ? undefined
      : (tokenizerSubfolder ?? subfolder);
    return tf.AutoTokenizer.from_pretrained(tokenizerModel, {
      revision: tokenizerSubfolder ? undefined : revision,
      ...(tokSubfolder ? { subfolder: tokSubfolder } : {}),
      progress_callback: report("tokenizer"),
    });
  }
  return loadLayaTokenizer({
    urlBase: hfUrl(model, revision, `${subfolder}/`),
    transformers: tf,
    fetchImpl,
    onProgress,
  });
}

function makeLayaSessions({
  sessionFactory, ortMod, fetchImpl, onProgress, encUrl, headUrlResolved, report,
}) {
  const createSession = sessionFactory
    ?? (async (url, opts) => {
      const report2 = (p) => onProgress?.(p);
      const modelBytes = await fetchCachedBytes(url, {
        fetchImpl, onProgress: report2, persist: true,
      });
      const external = await fetchOnnxExternalData(url, { fetchImpl, onProgress: report2 });
      const sessionOpts = external ? { ...opts, externalData: [external] } : opts;
      return ortMod.InferenceSession.create(modelBytes, sessionOpts);
    });
  const loadPair = async (providers) => {
    const opts = { executionProviders: providers, graphOptimizationLevel: "all" };
    const enc = await createSession(encUrl, { ...opts, progress_callback: report("encoder") });
    const hd = await createSession(headUrlResolved, { ...opts, progress_callback: report("head") });
    return { enc, hd };
  };
  return loadPair;
}

async function openLayaGraphs({
  loadPair, executionProviders, resolvedDevice, onProgress,
}) {
  try {
    const { enc, hd } = await loadPair(executionProviders);
    return { encoder: enc, head: hd, activeDevice: resolvedDevice };
  } catch (e) {
    if (resolvedDevice !== "webgpu") throw e;
    onProgress?.({ phase: `webgpu unavailable (${e?.message ?? e}) — retrying on wasm` });
    const { enc, hd } = await loadPair(["wasm"]);
    return { encoder: enc, head: hd, activeDevice: "wasm" };
  }
}

async function openLayaRuntime(opts = {}) {
  const {
    model = LAYA_DEFAULT_MODEL,
    revision = LAYA_DEFAULT_REVISION,
    subfolder = LAYA_DEFAULT_SUBFOLDER,
    encoderUrl = null,
    headUrl = null,
    tokenizerModel = null,
    tokenizerSubfolder = null,
    ort = null,
    transformers = null,
    fetchImpl = fetch,
    wasmPaths = null,
    device = "auto",
    sessionFactory = null,
    onProgress = null,
    maxLen = LAYA_DEFAULT_MAX_LEN,
    headMaxLen = LAYA_DEFAULT_HEAD_MAX_LEN,
    maxPrefixes = LAYA_DEFAULT_MAX_PREFIXES,
    temperatures = LAYA_DEFAULT_TEMPERATURES,
    temperatureByOptions = LAYA_DEFAULT_TEMPERATURES_BY_OPTIONS,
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
  const report = (phase) => (p) =>
    onProgress?.({ phase, file: p?.file ?? null, loaded: p?.loaded ?? null, total: p?.total ?? null });

  const tok = await loadLayaRuntimeTokenizer({
    tf, model, revision, subfolder, tokenizerModel, tokenizerSubfolder,
    fetchImpl, onProgress, report,
  });
  const adapter = layaTokenizerAdapter(tok);
  const encUrl = encoderUrl ?? hfUrl(model, revision, `${subfolder}/encoder_q8.onnx`);
  const headUrlResolved = headUrl ?? hfUrl(model, revision, `${subfolder}/head_q8.onnx`);
  const loadPair = makeLayaSessions({
    sessionFactory, ortMod, fetchImpl, onProgress,
    encUrl, headUrlResolved, report,
  });
  const { encoder, head, activeDevice } = await openLayaGraphs({
    loadPair, executionProviders, resolvedDevice, onProgress,
  });

  const info = {
    family: "laya",
    model,
    revision,
    device: activeDevice,
    dtype: "q8",
    maxLen,
    headMaxLen,
    maxPrefixes,
    temperature: clampTemperature(temperatureByOptions["noul:2"] ?? temperatures[2] ?? 1),
    temperatures: temperatures.map(clampTemperature),
    temperatureByOptions: Object.fromEntries(
      Object.entries(temperatureByOptions).map(([k, v]) => [k, clampTemperature(v)])),
  };
  return {
    ortMod, encoder, head, adapter, info,
    maxLen, headMaxLen, maxPrefixes, temperatures, temperatureByOptions,
  };
}

async function runLayaHeadQuestion(runtime, i, b, hidden, markerCounts) {
  const { ortMod, head } = runtime;
  const k = markerCounts[i];
  const int64 = (arr, dims) => new ortMod.Tensor("int64", arr, dims);
  const bool = (arr, dims) => new ortMod.Tensor("bool", arr, dims);
  const row = hidden.data.subarray(i * b.L * hidden.dims[2], (i + 1) * b.L * hidden.dims[2]);
  const rowHidden = new ortMod.Tensor(hidden.type, row, [1, b.L, hidden.dims[2]]);
  const rowMask = b.attention.subarray(i * b.L, (i + 1) * b.L);
  const rowPos = b.markerPos.subarray(i * b.M, i * b.M + k);
  const rowMarkerMask = b.markerMask.subarray(i * b.M, i * b.M + k);
  return head.run({
    hidden: rowHidden,
    attention_mask: int64(rowMask, [1, b.L]),
    marker_pos: int64(rowPos, [1, k]),
    marker_mask: bool(rowMarkerMask, [1, k]),
    qtype: int64(b.qtype.subarray(i, i + 1), [1]),
  });
}

async function runLayaDecide(runtime, state, questions) {
  const {
    ortMod, encoder, adapter, maxLen, headMaxLen, maxPrefixes,
    temperatures, temperatureByOptions,
  } = runtime;
  const t0 = now();
  const normalized = normalizeQuestions(questions);
  const items = normalized.map((q) =>
    buildLayaSequence({
      encode: adapter.encode, ids: adapter.ids, state, question: q,
      maxLen, headMaxLen, maxPrefixes,
    }));
  const b = collateLayaItems(items, adapter.pad);
  const int64 = (arr, dims) => new ortMod.Tensor("int64", arr, dims);

  const tEncode = now();
  const encOut = await encoder.run({
    input_ids: int64(b.inputIds, [b.n, b.L]),
    attention_mask: int64(b.attention, [b.n, b.L]),
  });
  const encoderMs = now() - tEncode;
  const hidden = encOut.hidden ?? encOut.last_hidden_state ?? encOut[Object.keys(encOut)[0]];

  const headLogits = [];
  const headPerQuestionMs = [];
  const markerCounts = items.map((it) => it.markers.length);
  const tHead = now();
  for (let i = 0; i < b.n; i++) {
    const tHeadTotal = now();
    const headOut = await runLayaHeadQuestion(runtime, i, b, hidden, markerCounts);
    const rowLogits = headOut.logits ?? headOut[Object.keys(headOut)[0]];
    headLogits.push(...Array.from(rowLogits.data, Number));
    headPerQuestionMs.push(Math.round(now() - tHeadTotal));
  }

  const answers = layaAnswersFromLogits({
    logits: headLogits,
    questions: normalized,
    markerCounts,
    temperatures,
    temperatureByOptions,
  });
  const length = Number(b.attention.reduce((a, v) => a + v, 0n));
  const headMs = now() - tHead;
  return {
    answers,
    truncated: items.some((it) => it.truncated),
    length,
    prompts: items.map((it) => adapter.decode(it.ids)),
    timings: {
      totalMs: Math.round(now() - t0),
      encoderMs: Math.round(encoderMs),
      headMs: Math.round(headMs),
      headPerQuestionMs,
    },
  };
}

export async function createLayaDecider(opts = {}) {
  const runtime = await openLayaRuntime(opts);
  const queue = createSerialQueue();
  return {
    info: runtime.info,
    decide: (state, questions) => queue(() => runLayaDecide(runtime, state, questions)),
    async dispose() {
      try { await runtime.encoder.release?.(); } catch (error) { reportOptionalFailure(error); }
      try { await runtime.head.release?.(); } catch (error) { reportOptionalFailure(error); }
    },
  };
}
