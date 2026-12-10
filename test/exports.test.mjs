import { test } from "node:test";
import assert from "node:assert/strict";

import * as api from "../src/index.mjs";

test("the public entry point exports the documented surface", () => {
  for (const name of [
    "createDecider",
    "registerDecisionFamily",
    "createDecisionRuntime",
    "listDecisionFamilies",
    "getDecisionFamily",
    "normalizeQuestions",
    "buildDecisionInput",
    "typedMarkerIds",
    "answersFromScores",
    "softmaxWithTemperature",
    "createLayaDecider",
    "createStrandsDecider",
    "createBekkoDecider",
    "createDecision2Decider",
    "createKevDecider",
    "createVegaDecider",
    "createClefDecider",
    "createDecision3Decider",
    "createDecisionTuneDecider",
    "createGemmaRouterDecider",
    "createDinahDecider",
    "createJuliaDecider",
    "createD1OmniDecider",
    "createStartLuxDecider",
    "createPplxDecider",
    "createJptDecider",
    "resolveDevice",
    "resolveDtype",
    "detectWebGPU",
    "loadModelConfig",
    "fetchCachedBytes",
    "fetchCachedJson",
  ]) {
    assert.equal(typeof api[name], "function", name);
  }
  assert.equal(typeof api.DEFAULT_MODEL, "string");
  assert.equal(typeof api.DEFAULT_REVISION, "string");
  assert.ok(Array.isArray(api.DEFAULT_MARKERS));
  assert.ok(api.QUESTION_TYPES.has("choice"));
});
