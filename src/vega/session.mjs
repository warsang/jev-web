import { fetchCachedBytes, fetchCachedJson, fetchOnnxExternalData } from "../fetch.mjs";
import { reportOptionalFailure } from "../util.mjs";

export function applyWasmPaths(ortMod, wasmPaths) {
  if (!wasmPaths) return;
  try {
    ortMod.env.wasm.wasmPaths = wasmPaths;
  } catch (error) {
    reportOptionalFailure(error);
  }
}

export function resolveVegaDevice(device, scope) {
  return device !== "auto"
    ? device
    : (scope?.navigator?.gpu ? "webgpu" : "wasm");
}

export function executionProvidersFor(device) {
  return device === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];
}

export async function loadOptionalConfig(url, fetchImpl) {
  try {
    return await fetchCachedJson(url, { fetchImpl, nullOn404: true });
  } catch (error) {
    reportOptionalFailure(error);
    return null;
  }
}

export function openVegaSessions({
  ortMod, fetchImpl, onProgress, sessionFactory, executionProviders, device,
}) {
  const create = sessionFactory
    ?? (async (url, opts) => {
      const bytes = await fetchCachedBytes(url, {
        fetchImpl, onProgress: (p) => onProgress?.(p), persist: true,
      });
      const external = await fetchOnnxExternalData(url, { fetchImpl });
      const sessionOpts = external ? { ...opts, externalData: [external] } : opts;
      return ortMod.InferenceSession.create(bytes, sessionOpts);
    });
  return async (url) => {
    try {
      return await create(url, { executionProviders, graphOptimizationLevel: "all" });
    } catch (e) {
      if (device !== "webgpu") throw e;
      onProgress?.({ phase: `webgpu unavailable (${e?.message ?? e}) — retrying on wasm` });
      return create(url, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    }
  };
}

export async function releaseVegaSessions(...sessions) {
  for (const session of sessions) {
    try {
      await session.release?.();
    } catch (error) {
      reportOptionalFailure(error);
    }
  }
}
