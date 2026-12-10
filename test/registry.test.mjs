/**
 * registry.mjs — multi-family runtime: registration, defaults merging,
 * ordered fallback and the shared DecideResult contract.
 */
import { test } from "node:test";
import assert from "node:assert/strict";

import {
  registerDecisionFamily,
  createDecisionRuntime,
  listDecisionFamilies,
  getDecisionFamily,
} from "../src/registry.mjs";
import { DECISIONTUNE_DEFAULT_MODEL, DECISIONTUNE_DEFAULT_REVISION } from "../src/decisiontune.mjs";
import { GEMMA_ROUTER_DEFAULT_MODEL, GEMMA_ROUTER_DEFAULT_REVISION } from "../src/gemmarouter.mjs";
import { DINAH_DEFAULT_MODEL, DINAH_DEFAULT_REVISION } from "../src/dinah.mjs";
import { JULIA_DEFAULT_MODEL, JULIA_DEFAULT_REVISION } from "../src/julia.mjs";
import { D1OMNI_DEFAULT_MODEL, D1OMNI_DEFAULT_REVISION } from "../src/d1omni.mjs";
import { STARTLUX_DEFAULT_MODEL, STARTLUX_DEFAULT_REVISION } from "../src/startlux.mjs";
import { PPLX_DEFAULT_MODEL, PPLX_DEFAULT_REVISION } from "../src/pplx.mjs";
import { JPT_DEFAULT_MODEL, JPT_DEFAULT_REVISION } from "../src/jpt.mjs";

function makeRuntime(id, opts) {
  return {
    info: { family: id, model: opts.model, echo: opts.echo },
    decide: async () => ({ answers: [], truncated: false, length: 0 }),
  };
}

test("built-in families are registered", () => {
  const ids = listDecisionFamilies();
  assert.ok(ids.includes("open-jev"));
  assert.ok(ids.includes("laya"));
  assert.ok(ids.includes("strands-decider"));
  assert.ok(ids.includes("bekko"));
  assert.equal(getDecisionFamily("open-jev").create.name, "createDecider");
  assert.equal(getDecisionFamily("laya").create.name, "createLayaDecider");
  assert.equal(getDecisionFamily("strands-decider").create.name, "createStrandsDecider");
  assert.equal(getDecisionFamily("bekko").create.name, "createBekkoDecider");
  assert.ok(ids.includes("decision2"));
  assert.equal(getDecisionFamily("decision2").create.name, "createDecision2Decider");
  assert.ok(ids.includes("vega"));
  assert.equal(getDecisionFamily("vega").create.name, "createVegaDecider");
  assert.ok(ids.includes("clef"));
  assert.equal(getDecisionFamily("clef").create.name, "createClefDecider");
  assert.ok(ids.includes("decision3"));
  assert.equal(getDecisionFamily("decision3").create.name, "createDecision3Decider");
  assert.ok(ids.includes("decisiontune"));
  assert.equal(getDecisionFamily("decisiontune").create.name, "createDecisionTuneDecider");
  assert.ok(ids.includes("gemma-router"));
  assert.equal(getDecisionFamily("gemma-router").create.name, "createGemmaRouterDecider");
  assert.ok(ids.includes("dinah"));
  assert.equal(getDecisionFamily("dinah").create.name, "createDinahDecider");
  assert.ok(ids.includes("julia"));
  assert.equal(getDecisionFamily("julia").create.name, "createJuliaDecider");
  assert.ok(ids.includes("d1-omni"));
  assert.equal(getDecisionFamily("d1-omni").create.name, "createD1OmniDecider");
  assert.ok(ids.includes("startlux"));
  assert.equal(getDecisionFamily("startlux").create.name, "createStartLuxDecider");
  assert.ok(ids.includes("pplx"));
  assert.equal(getDecisionFamily("pplx").create.name, "createPplxDecider");
  assert.ok(ids.includes("jpt"));
  assert.equal(getDecisionFamily("jpt").create.name, "createJptDecider");
  for (const [id, model, revision] of [
    ["dinah", DINAH_DEFAULT_MODEL, DINAH_DEFAULT_REVISION],
    ["decisiontune", DECISIONTUNE_DEFAULT_MODEL, DECISIONTUNE_DEFAULT_REVISION],
    ["gemma-router", GEMMA_ROUTER_DEFAULT_MODEL, GEMMA_ROUTER_DEFAULT_REVISION],
    ["julia", JULIA_DEFAULT_MODEL, JULIA_DEFAULT_REVISION],
    ["d1-omni", D1OMNI_DEFAULT_MODEL, D1OMNI_DEFAULT_REVISION],
    ["startlux", STARTLUX_DEFAULT_MODEL, STARTLUX_DEFAULT_REVISION],
    ["pplx", PPLX_DEFAULT_MODEL, PPLX_DEFAULT_REVISION],
    ["jpt", JPT_DEFAULT_MODEL, JPT_DEFAULT_REVISION],
  ]) {
    assert.equal(getDecisionFamily(id).defaults.model, model, `${id}: pinned model`);
    assert.equal(getDecisionFamily(id).defaults.revision, revision, `${id}: pinned revision`);
  }
});

test("registerDecisionFamily validates descriptors", () => {
  assert.throws(() => registerDecisionFamily("", { create() {} }), /id is required/);
  assert.throws(() => registerDecisionFamily("x", {}), /descriptor\.create is required/);
});

test("createDecisionRuntime merges family defaults with caller opts", async () => {
  let seen = null;
  registerDecisionFamily("echo", {
    defaults: { model: "default-model", echo: "default" },
    create: async (opts) => { seen = opts; return makeRuntime("echo", opts); },
  });
  const runtime = await createDecisionRuntime({ family: "echo", echo: "caller" });
  assert.equal(seen.model, "default-model", "default kept");
  assert.equal(seen.echo, "caller", "caller overrides");
  assert.equal(runtime.info.family, "echo");
  assert.equal(typeof runtime.decide, "function");
});

test("createDecisionRuntime falls back in order and reports each failure", async () => {
  const failures = [];
  registerDecisionFamily("broken", {
    create: async () => { throw new Error("boom"); },
  });
  registerDecisionFamily("second", {
    create: async () => { throw new Error("also broken"); },
  });
  const runtime = await createDecisionRuntime({
    family: "broken",
    fallback: ["second", "echo"],
    onFallback: (e) => failures.push(`${e.family}:${e.error.message}`),
  });
  assert.equal(runtime.info.family, "echo");
  assert.deepEqual(failures, ["broken:boom", "second:also broken"]);
});

test("createDecisionRuntime throws when nothing can be created", async () => {
  await assert.rejects(
    createDecisionRuntime({ family: "does-not-exist", fallback: [] }),
    /unknown decision family/,
  );
});

test("DecideResult contract is family-agnostic", async () => {
  registerDecisionFamily("contract", {
    create: async () => ({
      info: { family: "contract" },
      async decide() {
        return { answers: [{ type: "noul", noul: 0.5 }], truncated: false, length: 3, prompts: ["x"], timings: { totalMs: 1 } };
      },
      async dispose() {},
    }),
  });
  const runtime = await createDecisionRuntime({ family: "contract" });
  const result = await runtime.decide("state", [{ type: "noul", instructions: "?" }]);
  assert.deepEqual(Object.keys(result).sort(), ["answers", "length", "prompts", "timings", "truncated"]);
  await runtime.dispose();
});
