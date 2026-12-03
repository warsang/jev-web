import { hfUrl } from "../util.mjs";
import { fetchCachedJson, JsonParseError } from "../fetch.mjs";
import { STRANDS_CONFIG_FILES, STRANDS_KIND } from "./constants.mjs";

export function parseStrandsCalibration(config, fallback = {}) {
  const calibration = {
    temperature: fallback.temperature,
    temperaturesByKind: { ...(fallback.temperaturesByKind ?? {}) },
    ordinalSmoothing: fallback.ordinalSmoothing,
    maxLen: fallback.maxLen,
  };
  if (!config || typeof config !== "object") return calibration;

  const headType = config.head_type;
  if (headType !== undefined && headType !== "pointer") {
    throw new TypeError(
      `strands: checkpoint declares head_type "${headType}"; this runtime implements only the pointer head`);
  }

  const temperature = Number(config.temperature);
  if (Number.isFinite(temperature) && temperature > 0) {
    calibration.temperature = temperature;
  }
  if (config.temperature_by_kind && typeof config.temperature_by_kind === "object") {
    for (const kind of Object.keys(STRANDS_KIND)) {
      const t = Number(config.temperature_by_kind[kind]);
      if (Number.isFinite(t) && t > 0) calibration.temperaturesByKind[kind] = t;
    }
  }
  const smoothing = Number(config.ordinal_smoothing);
  if (Number.isFinite(smoothing) && smoothing >= 0) {
    calibration.ordinalSmoothing = smoothing;
  }
  const maxLen = Number(config.max_length);
  if (Number.isInteger(maxLen) && maxLen >= 512) calibration.maxLen = maxLen;
  return calibration;
}

export async function loadStrandsCalibration({
  model,
  revision = null,
  files = STRANDS_CONFIG_FILES,
  fetchImpl = fetch,
}) {
  for (const file of files) {
    const url = hfUrl(model, revision, file);
    let config;
    try {
      config = await fetchCachedJson(url, { fetchImpl, nullOn404: true });
    } catch (e) {
      if (e instanceof JsonParseError) {
        throw new Error(
          `strands: ${url} is not valid JSON: ${e.cause?.message ?? e.message}`,
          { cause: e },
        );
      }
      continue;
    }
    if (config == null) continue;
    return { calibration: parseStrandsCalibration(config), source: url };
  }
  return { calibration: parseStrandsCalibration(null), source: null };
}
