/**
 * registry.mjs — multi-family runtime for JEV-style typed-decision models.
 *
 * jev-web ships nine families today — open-jev (fused DeBERTa graph), Laya
 * (ModernBERT encoder + typed head), Strands Decider 2B (Qwen torso + pointer
 * head), Bekko System One v0 (cross-encoder), Decision 2.0 (Qwen3 + candidate
 * head), Kev (Qwen3 + pointer head), Vega 0.8B (frozen Qwen3.5 torso + latent
 * physics engine), clef (Qwen3 + joint schema head), and Decision 3.0 (d3
 * code readout) — and any third party can add its own without touching
 * core:
 *
 *   registerDecisionFamily("my-model", {
 *     defaults: { model: "org/my-typed-decision-ONNX", revision: "main" },
 *     create: async (opts) => ({ info, decide(state, questions), dispose? }),
 *   });
 *
 *   const runtime = await createDecisionRuntime({ family: "my-model" });
 *
 * `createDecisionRuntime` tries the requested family, then any `fallback`
 * families in order, reporting each failure through `onFallback`. The returned
 * object always exposes the shared contract:
 *   { info: { family, ... }, decide(state, questions) -> DecideResult, dispose? }
 * where DecideResult is `{ answers, truncated, length, prompts?, timings? }`.
 *
 * Truncation contract — one rule for every family:
 *
 *   `truncated` is `true` iff a piece of *user text* (the state, a question's
 *   instructions, or an option) was shortened to fit the model. Padding,
 *   batching and delimiter bookkeeping never set it; neither does a family
 *   that trims nothing. Text that cannot be shortened safely is not dropped
 *   silently — the family throws instead: `DecisionInputTooLongError` for
 *   open-jev (the laid-out sequence exceeds `maxLen`), and `RangeError` for
 *   laya (a question has more options than `max_prefixes`), strands
 *   (shortening the instructions would eat an option), decision2 (a prompt
 *   exceeds `maxLength`), kev (a branch exceeds `max_branch_tokens`, or the
 *   branches leave no room for the state), vega's split export (the state
 *   does not fit `maxLen`), and decision3 (a prompt exceeds `maxLen`).
 *
 * A caller can therefore read `truncated === true` as "the answer was
 * produced with less text than I sent", and `false` as "the model saw
 * everything" — never as a silent maybe.
 */

import { createDecider } from "./session.mjs";
import { DEFAULT_MODEL, DEFAULT_REVISION } from "./config.mjs";
import {
  createLayaDecider,
  LAYA_DEFAULT_MODEL,
  LAYA_DEFAULT_REVISION,
  LAYA_DEFAULT_SUBFOLDER,
} from "./laya.mjs";
import {
  createStrandsDecider,
  STRANDS_DEFAULT_MODEL,
  STRANDS_DEFAULT_REVISION,
} from "./strands.mjs";
import {
  createBekkoDecider,
  BEKKO_DEFAULT_MODEL,
  BEKKO_DEFAULT_REVISION,
} from "./bekko.mjs";
import {
  createDecision2Decider,
  DECISION2_DEFAULT_MODEL,
  DECISION2_DEFAULT_REVISION,
} from "./decision2.mjs";
import {
  createKevDecider,
  KEV_DEFAULT_MODEL,
  KEV_DEFAULT_REVISION,
} from "./kev.mjs";

import {
  createVegaDecider,
  VEGA_DEFAULT_MODEL,
  VEGA_DEFAULT_REVISION,
} from "./vega.mjs";

import {
  createClefDecider,
  CLEF_DEFAULT_MODEL,
  CLEF_DEFAULT_REVISION,
} from "./clef.mjs";

import {
  createDecision3Decider,
  DECISION3_DEFAULT_MODEL,
  DECISION3_DEFAULT_REVISION,
} from "./decision3.mjs";

import {
  createDecisionTuneDecider,
  DECISIONTUNE_DEFAULT_MODEL,
  DECISIONTUNE_DEFAULT_REVISION,
} from "./decisiontune.mjs";

import {
  createGemmaRouterDecider,
  GEMMA_ROUTER_DEFAULT_MODEL,
  GEMMA_ROUTER_DEFAULT_REVISION,
} from "./gemmarouter.mjs";

import {
  createDinahDecider,
  DINAH_DEFAULT_MODEL,
  DINAH_DEFAULT_REVISION,
} from "./dinah.mjs";

import {
  createJuliaDecider,
  JULIA_DEFAULT_MODEL,
  JULIA_DEFAULT_REVISION,
} from "./julia.mjs";

import {
  createD1OmniDecider,
  D1OMNI_DEFAULT_MODEL,
  D1OMNI_DEFAULT_REVISION,
} from "./d1omni.mjs";

import {
  createStartLuxDecider,
  STARTLUX_DEFAULT_MODEL,
  STARTLUX_DEFAULT_REVISION,
} from "./startlux.mjs";

import {
  createPplxDecider,
  PPLX_DEFAULT_MODEL,
  PPLX_DEFAULT_REVISION,
} from "./pplx.mjs";

import {
  createJptDecider,
  JPT_DEFAULT_MODEL,
  JPT_DEFAULT_REVISION,
} from "./jpt.mjs";

const families = new Map();

/**
 * Register (or replace) a decision family.
 * @param {string} id short stable identifier, e.g. "open-jev"
 * @param {{create:(opts:object)=>Promise<object>, defaults?:object}} descriptor
 */
export function registerDecisionFamily(id, descriptor) {
  if (!id || typeof id !== "string") throw new TypeError("registerDecisionFamily: id is required");
  if (!descriptor || typeof descriptor.create !== "function") {
    throw new TypeError(`registerDecisionFamily(${id}): descriptor.create is required`);
  }
  families.set(id, { defaults: {}, ...descriptor });
  return id;
}

/** @returns {string[]} registered family ids in registration order. */
export function listDecisionFamilies() {
  return [...families.keys()];
}

export function getDecisionFamily(id) {
  return families.get(id) ?? null;
}

registerDecisionFamily("open-jev", {
  defaults: { model: DEFAULT_MODEL, revision: DEFAULT_REVISION },
  create: createDecider,
});

registerDecisionFamily("laya", {
  defaults: {
    model: LAYA_DEFAULT_MODEL,
    revision: LAYA_DEFAULT_REVISION,
    subfolder: LAYA_DEFAULT_SUBFOLDER,
  },
  create: createLayaDecider,
});

registerDecisionFamily("strands-decider", {
  defaults: {
    model: STRANDS_DEFAULT_MODEL,
    revision: STRANDS_DEFAULT_REVISION,
  },
  create: createStrandsDecider,
});

registerDecisionFamily("bekko", {
  defaults: {
    model: BEKKO_DEFAULT_MODEL,
    revision: BEKKO_DEFAULT_REVISION,
  },
  create: createBekkoDecider,
});

registerDecisionFamily("decision2", {
  defaults: {
    model: DECISION2_DEFAULT_MODEL,
    revision: DECISION2_DEFAULT_REVISION,
  },
  create: createDecision2Decider,
});

registerDecisionFamily("kev", {
  defaults: {
    model: KEV_DEFAULT_MODEL,
    revision: KEV_DEFAULT_REVISION,
  },
  create: createKevDecider,
});

registerDecisionFamily("vega", {
  defaults: {
    model: VEGA_DEFAULT_MODEL,
    revision: VEGA_DEFAULT_REVISION,
  },
  create: createVegaDecider,
});

registerDecisionFamily("clef", {
  defaults: {
    model: CLEF_DEFAULT_MODEL,
    revision: CLEF_DEFAULT_REVISION,
  },
  create: createClefDecider,
});

registerDecisionFamily("decision3", {
  defaults: {
    model: DECISION3_DEFAULT_MODEL,
    revision: DECISION3_DEFAULT_REVISION,
  },
  create: createDecision3Decider,
});

registerDecisionFamily("decisiontune", {
  defaults: {
    model: DECISIONTUNE_DEFAULT_MODEL,
    revision: DECISIONTUNE_DEFAULT_REVISION,
  },
  create: createDecisionTuneDecider,
});

registerDecisionFamily("gemma-router", {
  defaults: {
    model: GEMMA_ROUTER_DEFAULT_MODEL,
    revision: GEMMA_ROUTER_DEFAULT_REVISION,
  },
  create: createGemmaRouterDecider,
});

registerDecisionFamily("dinah", {
  defaults: {
    model: DINAH_DEFAULT_MODEL,
    revision: DINAH_DEFAULT_REVISION,
  },
  create: createDinahDecider,
});

registerDecisionFamily("julia", {
  defaults: {
    model: JULIA_DEFAULT_MODEL,
    revision: JULIA_DEFAULT_REVISION,
  },
  create: createJuliaDecider,
});

registerDecisionFamily("d1-omni", {
  defaults: {
    model: D1OMNI_DEFAULT_MODEL,
    revision: D1OMNI_DEFAULT_REVISION,
  },
  create: createD1OmniDecider,
});

registerDecisionFamily("startlux", {
  defaults: {
    model: STARTLUX_DEFAULT_MODEL,
    revision: STARTLUX_DEFAULT_REVISION,
  },
  create: createStartLuxDecider,
});

registerDecisionFamily("pplx", {
  defaults: {
    model: PPLX_DEFAULT_MODEL,
    revision: PPLX_DEFAULT_REVISION,
  },
  create: createPplxDecider,
});

registerDecisionFamily("jpt", {
  defaults: {
    model: JPT_DEFAULT_MODEL,
    revision: JPT_DEFAULT_REVISION,
  },
  create: createJptDecider,
});

/**
 * Create a decision runtime, preferring `family` and falling back in order.
 * @param {{family?:string, fallback?:string[], onFallback?:Function}} [opts]
 * @returns {Promise<{info:object, decide:Function, dispose?:Function}>}
 */
export async function createDecisionRuntime({
  family = "laya",
  fallback = [],
  onFallback = null,
  ...opts
} = {}) {
  const order = [family, ...(Array.isArray(fallback) ? fallback : [])].filter(Boolean);
  let lastError = null;
  for (const id of order) {
    const descriptor = families.get(id);
    if (!descriptor) {
      lastError = new Error(`unknown decision family "${id}"`);
      onFallback?.({ family: id, error: lastError });
      continue;
    }
    try {
      const runtime = await descriptor.create({ ...descriptor.defaults, ...opts });
      return {
        ...runtime,
        info: { family: id, ...(runtime?.info ?? {}) },
      };
    } catch (error) {
      lastError = error;
      onFallback?.({ family: id, error });
    }
  }
  throw lastError ?? new Error("createDecisionRuntime: no family could be created");
}