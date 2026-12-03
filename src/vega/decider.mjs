import { VEGA_DEFAULT_MODEL, VEGA_DEFAULT_REVISION, VEGA_VARIANTS } from "./constants.mjs";
import { createVegaFusedDecider } from "./fused.mjs";
import { createVegaSplitDecider } from "./split.mjs";

export async function createVegaDecider(opts = {}) {
  const variant = opts.variant ?? null;
  const preset = variant === null ? null : VEGA_VARIANTS[variant];
  if (variant !== null && !preset) {
    throw new TypeError(
      `vega: unknown variant "${variant}" (${Object.keys(VEGA_VARIANTS).join(", ")})`);
  }
  const format = opts.format ?? preset?.format ?? "fused";
  if (format !== "fused" && format !== "split") {
    throw new TypeError(`vega: format must be "fused" or "split" (got ${JSON.stringify(format)})`);
  }
  const isDefaultTarget = (opts.model ?? VEGA_DEFAULT_MODEL) === VEGA_DEFAULT_MODEL
    && (opts.revision ?? VEGA_DEFAULT_REVISION) === VEGA_DEFAULT_REVISION;
  const usePreset = preset && isDefaultTarget;
  const resolved = {
    model: usePreset ? preset.model : (opts.model ?? VEGA_DEFAULT_MODEL),
    revision: usePreset ? preset.revision : (opts.revision ?? VEGA_DEFAULT_REVISION),
    subfolder: opts.subfolder ?? preset?.subfolder ?? null,
  };
  return format === "split"
    ? createVegaSplitDecider(opts, resolved)
    : createVegaFusedDecider({ ...opts, ...resolved });
}
