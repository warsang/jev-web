import { test } from "node:test";
import assert from "node:assert/strict";

import * as vegaConstants from "../src/vega/constants.mjs";
import * as vegaPrompt from "../src/vega/prompt.mjs";
import * as vegaBatch from "../src/vega/batch.mjs";
import * as vegaAnswers from "../src/vega/answers.mjs";
import * as vegaPerception from "../src/vega/perception.mjs";
import * as vegaSession from "../src/vega/session.mjs";
import * as vegaFused from "../src/vega/fused.mjs";
import * as vegaSplit from "../src/vega/split.mjs";
import * as vegaDecider from "../src/vega/decider.mjs";

import * as strandsConstants from "../src/strands/constants.mjs";
import * as strandsCalibration from "../src/strands/calibration.mjs";
import * as strandsProtocol from "../src/strands/protocol.mjs";
import * as strandsBatch from "../src/strands/batch.mjs";
import * as strandsAnswers from "../src/strands/answers.mjs";
import * as strandsDecider from "../src/strands/decider.mjs";

import * as decision3Constants from "../src/decision3/constants.mjs";
import * as decision3Protocol from "../src/decision3/protocol.mjs";
import * as decision3Answers from "../src/decision3/answers.mjs";
import * as decision3Batch from "../src/decision3/batch.mjs";
import * as decision3Decider from "../src/decision3/decider.mjs";

import * as layaConstants from "../src/laya/constants.mjs";
import * as layaProtocol from "../src/laya/protocol.mjs";
import * as layaTokenizer from "../src/laya/tokenizer.mjs";
import * as layaDecider from "../src/laya/decider.mjs";

import * as clefConstants from "../src/clef/constants.mjs";
import * as clefProtocol from "../src/clef/protocol.mjs";
import * as clefDecider from "../src/clef/decider.mjs";

import * as bekkoConstants from "../src/bekko/constants.mjs";
import * as bekkoProtocol from "../src/bekko/protocol.mjs";
import * as bekkoDecider from "../src/bekko/decider.mjs";

import * as kevConstants from "../src/kev/constants.mjs";
import * as kevProtocol from "../src/kev/protocol.mjs";
import * as kevDecider from "../src/kev/decider.mjs";

import * as decision2Constants from "../src/decision2/constants.mjs";
import * as decision2Protocol from "../src/decision2/protocol.mjs";
import * as decision2Decider from "../src/decision2/decider.mjs";

import * as decisionTuneConstants from "../src/decisiontune/constants.mjs";
import * as decisionTuneProtocol from "../src/decisiontune/protocol.mjs";
import * as decisionTuneDecider from "../src/decisiontune/decider.mjs";

import * as gemmaRouterConstants from "../src/gemmarouter/constants.mjs";
import * as gemmaRouterProtocol from "../src/gemmarouter/protocol.mjs";
import * as gemmaRouterDecider from "../src/gemmarouter/decider.mjs";

import * as dinahConstants from "../src/dinah/constants.mjs";
import * as dinahProtocol from "../src/dinah/protocol.mjs";
import * as dinahDecider from "../src/dinah/decider.mjs";

import * as juliaConstants from "../src/julia/constants.mjs";
import * as juliaProtocol from "../src/julia/protocol.mjs";
import * as juliaDecider from "../src/julia/decider.mjs";

import * as d1OmniConstants from "../src/d1omni/constants.mjs";
import * as d1OmniProtocol from "../src/d1omni/protocol.mjs";
import * as d1OmniDecider from "../src/d1omni/decider.mjs";

import * as startLuxConstants from "../src/startlux/constants.mjs";
import * as startLuxProtocol from "../src/startlux/protocol.mjs";
import * as startLuxDecider from "../src/startlux/decider.mjs";

import * as pplxConstants from "../src/pplx/constants.mjs";
import * as pplxProtocol from "../src/pplx/protocol.mjs";
import * as pplxDecider from "../src/pplx/decider.mjs";

import * as jptConstants from "../src/jpt/constants.mjs";
import * as jptProtocol from "../src/jpt/protocol.mjs";
import * as jptDecider from "../src/jpt/decider.mjs";

test("vega split modules keep the protocol and wiring contract", () => {
  assert.equal(vegaConstants.VEGA_DEFAULT_MODEL, "warsang/vega-08b-web");
  assert.equal(vegaConstants.VEGA_QTYPE.choice, 0);
  assert.equal(vegaPrompt.vegaJsonDumps({ a: 1 }), '{"a": 1}');
  assert.deepEqual(vegaPrompt.vegaOptionTexts({ t: "choice", crit: { a: null } }), ["a"]);
  assert.equal(typeof vegaBatch.packVegaBatch, "function");
  assert.equal(typeof vegaBatch.packVegaChunks, "function");
  assert.equal(vegaAnswers.vegaThermalFeatures({
    kinetic: [0], nearest: [0], stepsUsed: [1], nOpts: [2], maxSteps: 2,
  }).length, 1);
  assert.equal(vegaPerception.vegaRoute([0.2, 0.8]), 1);
  assert.deepEqual(Array.from(vegaPerception.vegaTextPositions(2)), [0n, 1n, 0n, 1n, 0n, 1n]);
  assert.equal(vegaSession.resolveVegaDevice("auto", {}), "wasm");
  assert.deepEqual(vegaSession.executionProvidersFor("webgpu"), ["webgpu", "wasm"]);
  assert.equal(typeof vegaSession.openVegaSessions, "function");
  assert.equal(typeof vegaFused.createVegaFusedDecider, "function");
  assert.equal(typeof vegaSplit.createVegaSplitDecider, "function");
  assert.equal(typeof vegaDecider.createVegaDecider, "function");
});

test("strands split modules keep the calibration and answer contract", () => {
  assert.equal(strandsConstants.STRANDS_DEFAULT_MAX_LEN, 4096);
  assert.equal(strandsConstants.STRANDS_KIND.noul, "noul");
  assert.equal(strandsCalibration.parseStrandsCalibration({ temperature: 2 }).temperature, 2);
  assert.equal(strandsProtocol.renderStrandsContent("  state  "), "state");
  assert.equal(typeof strandsBatch.buildStrandsBatch, "function");
  assert.equal(typeof strandsBatch.collateStrandsItems, "function");
  assert.equal(strandsAnswers.strandsChoiceConfidence([1]), 1);
  assert.equal(strandsAnswers.strandsScoreConfidence([0.5, 0.5]), 0);
  assert.equal(typeof strandsDecider.createStrandsDecider, "function");
});

test("decision3 split modules keep the code-readout contract", () => {
  assert.equal(decision3Constants.DECISION3_MAX_OPTIONS, 255);
  assert.equal(decision3Constants.decision3CandidateCodes().length, 702);
  assert.equal(decision3Protocol.renderDecision3Json({ a: 1 }), '{"a": 1}');
  assert.equal(decision3Protocol.renderDecision3Canonical({ b: 2, a: 1 }), '{"a":1,"b":2}');
  assert.deepEqual(
    decision3Answers.decision3ProbsFromLogits({ logits: [0, 0], rowWidth: 2, counts: [2] }),
    [[0.5, 0.5]],
  );
  assert.equal(decision3Answers.decision3Confidence([1]), 1);
  const batch = decision3Batch.packDecision3Batch({
    sequences: [[1, 2], [3]], counts: [2, 1], padId: 0,
  });
  assert.equal(batch.B, 2);
  assert.equal(batch.width, 2);
  assert.deepEqual(Array.from(batch.inputIds), [1n, 2n, 0n, 3n]);
  assert.deepEqual(Array.from(batch.attention), [1n, 1n, 0n, 1n]);
  assert.equal(typeof decision3Decider.createDecision3Decider, "function");
});

test("laya split modules keep the sequence and tokenizer contract", () => {
  assert.equal(layaConstants.LAYA_DEFAULT_MAX_LEN, 1024);
  assert.equal(layaConstants.clampTemperature(99), 5);
  assert.equal(layaConstants.layaTempBucket(0, 3), "choice:3-5");
  assert.deepEqual(
    layaProtocol.renderLayaOptions({ type: "choice", options: ["a", "b"] }),
    ["a", "b"],
  );
  assert.equal(typeof layaProtocol.buildLayaSequence, "function");
  assert.equal(typeof layaProtocol.collateLayaItems, "function");
  const tok = (text) => ({ input_ids: { data: [9, 8] }, text });
  tok.cls_token_id = 1;
  tok.sep_token_id = 2;
  tok.mask_token_id = 3;
  tok.pad_token_id = 0;
  tok.encode = () => [1];
  tok.decode = () => "decoded";
  const adapter = layaTokenizer.layaTokenizerAdapter(tok);
  assert.deepEqual(adapter.ids, { cls: 1, sep: 2, mask: 3 });
  assert.equal(adapter.pad, 0);
  assert.deepEqual(adapter.encode("x"), [9, 8]);
  assert.equal(adapter.decode([1]), "decoded");
  assert.equal(typeof layaDecider.createLayaDecider, "function");
});

test("clef split modules keep the record and answer contract", () => {
  assert.equal(clefConstants.CLEF_QTYPE.noul, 0);
  assert.equal(clefConstants.CLEF_DEFAULT_MAX_LEN, 16384);
  assert.equal(clefProtocol.renderClefContent({ b: 1, a: 2 }), '{"a":2,"b":1}');
  assert.deepEqual(
    clefProtocol.clefQuestionOptions({ type: "score", options: ["a", "b"] }),
    { keys: ["0", "1"], descriptions: ["a", "b"] },
  );
  assert.equal(typeof clefProtocol.encodeClefRecord, "function");
  assert.equal(typeof clefProtocol.packClefBatch, "function");
  assert.equal(typeof clefDecider.createClefDecider, "function");
});

test("bekko split modules keep the candidate contract", () => {
  assert.equal(bekkoConstants.BEKKO_DEFAULT_SUBDIR, "onnx_browser");
  assert.equal(bekkoConstants.BEKKO_DEFAULT_YES, "Yes, the condition in the question holds.");
  assert.equal(bekkoProtocol.renderBekkoContent("  state  "), "state");
  assert.deepEqual(bekkoProtocol.bekkoSoftmax([0, 0]), [0.5, 0.5]);
  assert.equal(typeof bekkoProtocol.renderBekkoRequest, "function");
  assert.equal(typeof bekkoProtocol.tokenizeBekkoRequest, "function");
  assert.equal(typeof bekkoDecider.createBekkoDecider, "function");
});

test("kev split modules keep the delimiter contract", () => {
  assert.equal(kevConstants.KEV_DEFAULT_MODEL, "onnx-community/kev-0.6b-ONNX");
  assert.equal(kevConstants.KEV_VARIANTS["4b"].bytes, 2_520_000_000);
  assert.equal(kevProtocol.escapeKevText("<|box_start|>"), "<¦box_start¦>");
  assert.equal(typeof kevProtocol.packKevSequence, "function");
  assert.equal(typeof kevDecider.createKevDecider, "function");
});

test("decision2 split modules keep the option and answer contract", () => {
  assert.equal(decision2Constants.DECISION2_MAX_INPUT_TOKENS, 8192);
  assert.equal(decision2Constants.DECISION2_VARIANTS.sol.maxLength, 16384);
  assert.equal(decision2Protocol.renderDecision2Content({ b: 1, a: 2 }), '{"a":2,"b":1}');
  assert.deepEqual(
    decision2Protocol.renderDecision2Options({ type: "score", options: ["a", "b"] }),
    [{ key: "0", description: "a" }, { key: "1", description: "b" }],
  );
  assert.equal(typeof decision2Protocol.buildDecision2Segments, "function");
  assert.equal(typeof decision2Decider.createDecision2Decider, "function");
});

test("decisiontune split modules keep the mask-readout contract", () => {
  assert.equal(decisionTuneConstants.DECISIONTUNE_MAX_LEN, 8192);
  assert.equal(decisionTuneConstants.DECISIONTUNE_SPECIAL_TOKENS.length, 5);
  assert.equal(decisionTuneProtocol.renderDecisionTuneState({ b: 1, a: "x" }), "b: 1 | a: x");
  assert.equal(decisionTuneProtocol.renderDecisionTuneOption("refund_now", null), "refund now");
  assert.equal(decisionTuneProtocol.cleanDecisionTuneText("a [MASK] b"), "a   b");
  assert.equal(typeof decisionTuneProtocol.encodeDecisionTuneQuestion, "function");
  assert.equal(typeof decisionTuneDecider.createDecisionTuneDecider, "function");
});

test("gemma-router split modules keep the bi-encoder and null-gate contract", () => {
  assert.equal(gemmaRouterConstants.GEMMA_ROUTER_TEMPERATURE, 0.05);
  assert.equal(gemmaRouterConstants.GEMMA_ROUTER_MAX_OPTIONS, 16);
  assert.equal(
    gemmaRouterProtocol.renderGemmaRouterQuery("s", { instructions: "q" }),
    "task: classification | query: State: s\nQuestion: q");
  assert.equal(
    gemmaRouterProtocol.renderGemmaRouterOption("refund", "wants money back"),
    "title: none | text: refund: wants money back");
  assert.deepEqual(
    gemmaRouterProtocol.gemmaRouterSims([1, 0], [[1, 0], [0, 1]]), [1, 0]);
  assert.equal(
    gemmaRouterConstants.GEMMA_ROUTER_NULL_REGEX.test("none of the above"), true);
  assert.equal(typeof gemmaRouterProtocol.gemmaRouterApplyNullGate, "function");
  assert.equal(typeof gemmaRouterDecider.createGemmaRouterDecider, "function");
});

test("dinah split modules keep the calibration and marker contract", () => {
  assert.equal(dinahConstants.DINAH_QTYPE.choice, 1);
  assert.equal(dinahConstants.DINAH_DEFAULTS.padMultiple, 64);
  assert.deepEqual(dinahConstants.DINAH_TEMPERATURE[0].length, 8);
  assert.equal(dinahProtocol.renderDinahContent({ b: 1, a: 2 }), '{"a":2,"b":1}');
  assert.equal(dinahProtocol.dinahTemperature(1, 4), 1.4);
  assert.equal(dinahProtocol.dinahConfidence(0, [1, 0]), 0.5);
  assert.equal(typeof dinahProtocol.packDinahBatch, "function");
  assert.equal(typeof dinahDecider.createDinahDecider, "function");
});

test("julia split modules keep the marker and display contract", () => {
  assert.equal(juliaConstants.JULIA_QTYPE.score, 1);
  assert.equal(juliaConstants.JULIA_MAX_OPTIONS, 20);
  assert.equal(juliaProtocol.renderJuliaContent({ b: 1, a: [true, null] }), '{"b": 1, "a": [true, null]}');
  assert.deepEqual(juliaProtocol.juliaOptionTexts({ type: "noul" }), ["no", "yes"]);
  assert.deepEqual(juliaProtocol.juliaDisplayProbabilities([0.97, 0.02, 0.01]), [1, 0, 0]);
  assert.equal(typeof juliaProtocol.bufferJuliaBatch, "function");
  assert.equal(typeof juliaDecider.createJuliaDecider, "function");
});

test("d1-omni split modules keep the reserved-token contract", () => {
  assert.equal(d1OmniConstants.D1OMNI_MAX_POSITIONS, 896);
  assert.equal(d1OmniConstants.D1OMNI_RESERVED.decide, "<|reserved_11|>");
  assert.equal(d1OmniProtocol.renderD1OmniContent({ b: 1 }), '{"b": 1}');
  assert.equal(typeof d1OmniProtocol.buildD1OmniPrompt, "function");
  assert.equal(typeof d1OmniDecider.createD1OmniDecider, "function");
});

test("startlux split modules keep the letter-readout contract", () => {
  assert.equal(startLuxConstants.STARTLUX_MAX_OPTIONS, 26);
  assert.equal(startLuxConstants.STARTLUX_LETTER_TOKEN_IDS.length, 26);
  assert.equal(startLuxProtocol.startLuxLetterIndex("B"), 1);
  assert.deepEqual(
    startLuxProtocol.startLuxProbabilities([0, 0], 1),
    [0.5, 0.5]);
  assert.equal(typeof startLuxProtocol.buildStartLuxPrompt, "function");
  assert.equal(typeof startLuxDecider.createStartLuxDecider, "function");
});

test("pplx split modules keep the code-readout contract", () => {
  assert.equal(pplxConstants.PPLX_MAX_LEN, 2048);
  assert.equal(pplxConstants.PPLX_CODES.length, 255);
  assert.equal(pplxProtocol.pplxCodeForIndex(25), "Z");
  assert.equal(pplxProtocol.pplxCodeForIndex(26), "AA");
  assert.equal(typeof pplxProtocol.buildPplxPrompt, "function");
  assert.equal(typeof pplxDecider.createPplxDecider, "function");
});

test("jpt split modules keep the chat-choice contract", () => {
  assert.equal(jptConstants.JPT_TEMPERATURE, 1.036);
  assert.equal(jptConstants.JPT_LETTERS.length, 255);
  assert.equal(jptProtocol.jptOptionLetters(2).length, 2);
  assert.equal(typeof jptProtocol.buildJptPrompt, "function");
  assert.equal(typeof jptProtocol.jptStateInputs, "function");
  assert.equal(typeof jptDecider.createJptDecider, "function");
});
