/**
 * vega.mjs — Vega 0.8B family (frozen Qwen3.5 backbone + latent decision-physics engine).
 *
 * Vega is the "System One" decision model by the Laya author: the language model
 * is frozen and never trained; everything learned lives in a small physics
 * engine on top of it (github.com/nandakishorm/vega-08b-public-intents ships
 * the reference `vega_common.py` / `vega_api.py`):
 *
 *   prompt (template 0, built by buildVegaPrompt — mirrors build_prompt):
 *     [BOS] Observation:\n <state> \n\nMeasurement (choice|score|boolean): <instructions>
 *     \nPossible outcomes: \n* <opt> … \nOutcome:
 *   perception: one causal read up to the deepest captured layer (13 and 19 of
 *     24), each span mean-pooled -> item feats [B, 2, 3, d] (state / question /
 *     last token) + option feats [B, K, 1, d] + state chunk means for the
 *     memory reader;
 *   engine: the state becomes a world latent, the question drops a particle
 *     into a 64-d space whose landscape holds one Gaussian well per option, a
 *     damped symplectic integrator with a selective-SSM thermostat runs up to
 *     n_steps steps (settled particles freeze), and the Boltzmann occupancy of
 *     the wells is the answer distribution;
 *   calibration: thermal — tau depends on the particle's physical state
 *     (residual kinetic energy, distance to the nearest well, steps used,
 *     number of options), fitted per question type and shipped in
 *     vega_config.json; split-conformal prediction sets and an abstain flag
 *     come from the same energies, plus an "unbound particle" OOD signal.
 *
 * The fused export lives in ./vega/fused.mjs, the split export in
 * ./vega/split.mjs, and the shared protocol in ./vega/prompt.mjs,
 * ./vega/batch.mjs, ./vega/answers.mjs and ./vega/perception.mjs.
 */
import "./vega/constants.mjs";
import "./vega/prompt.mjs";
import "./vega/batch.mjs";
import "./vega/answers.mjs";
import "./vega/perception.mjs";
import "./vega/session.mjs";
import "./vega/fused.mjs";
import "./vega/split.mjs";
import "./vega/decider.mjs";

export { createVegaDecider } from "./vega/decider.mjs";
export {
  VEGA_DEFAULT_MODEL,
  VEGA_DEFAULT_REVISION,
  VEGA_TORSO_FILE,
  VEGA_ENGINE_FILE,
  VEGA_Q8_DEFAULT_MODEL,
  VEGA_Q8_DEFAULT_REVISION,
  VEGA_Q8_DEFAULT_SUBFOLDER,
  VEGA_Q8_EMBED_FILE,
  VEGA_Q8_DECODER_FILE,
  VEGA_Q8_ENGINE_FILE,
  VEGA_VARIANTS,
  VEGA_QTYPE,
  VEGA_QTYPE_NAMES,
  VEGA_DEFAULTS,
  VEGA_DEFAULT_THETA,
} from "./vega/constants.mjs";
export {
  vegaQuestionDef,
  vegaJsonDumps,
  renderVegaText,
  vegaOptionTexts,
  buildVegaPrompt,
} from "./vega/prompt.mjs";
export { packVegaBatch, packVegaChunks } from "./vega/batch.mjs";
export {
  vegaThermalProbabilities,
  vegaThermalFeatures,
  vegaAnswers,
  vegaOptionLabels,
} from "./vega/answers.mjs";
export {
  vegaRoute,
  vegaTextPositions,
  emptyVegaPast,
  poolVegaHidden,
} from "./vega/perception.mjs";
