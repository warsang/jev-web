import { softmaxWithTemperature } from "../answers.mjs";
import { argmax } from "../util.mjs";
import { VEGA_DEFAULTS, VEGA_DEFAULT_THETA, VEGA_QTYPE_NAMES } from "./constants.mjs";

export function vegaThermalProbabilities({
  logits, rowWidth, qtypes, phys, nOpts,
  theta = VEGA_DEFAULT_THETA,
  thetaByRow = null,
}) {
  const rows = Number(logits.length / rowWidth);
  const out = [];
  for (let b = 0; b < rows; b++) {
    const k = nOpts[b];
    const t = thetaByRow ? (thetaByRow[b] ?? theta[0]) : (theta[qtypes[b]] ?? theta[0]);
    let logTau = t[0];
    for (let f = 0; f < 4; f++) logTau += t[1 + f] * phys[b * 4 + f];
    const tau = Math.exp(Math.min(Math.log(20), Math.max(Math.log(0.2), logTau)));
    out.push(softmaxWithTemperature(
      Array.from(logits.slice(b * rowWidth, b * rowWidth + k)), tau));
  }
  return out;
}

export function vegaThermalFeatures({ kinetic, nearest, stepsUsed, nOpts, maxSteps }) {
  const out = [];
  for (let b = 0; b < nOpts.length; b++) {
    out.push([
      Math.log1p(kinetic[b]),
      Math.log1p(nearest[b]),
      stepsUsed[b] / Math.max(1, maxSteps),
      Math.log(Math.max(2, nOpts[b])),
    ]);
  }
  return out;
}

export function vegaAnswers({
  probs, qtypes, physics, rawLogits, rowWidth, calibration, questions, labels,
  alpha = VEGA_DEFAULTS.alpha, risk = VEGA_DEFAULTS.risk,
  calibrations = null, adapterNames = null, gates = null, routes = null,
}) {
  const answers = [];
  labels.forEach((optionLabels, r) => {
    const p = probs[r];
    const k = optionLabels.length;
    const qtype = VEGA_QTYPE_NAMES[qtypes[r]];
    const cal = calibrations?.[r] ?? calibration;
    const conf = Math.max(...p);
    const best = argmax(p);
    const th = cal?.conformal?.[qtype]?.[String(alpha)];
    const predictionSet = th === undefined ? null
      : optionLabels.filter((_, i) => i === best || p[i] >= Math.max(1 - th, 1e-12));
    let bestLogit = -Infinity;
    for (let j = 0; j < k; j++) bestLogit = Math.max(bestLogit, rawLogits[r * rowWidth + j]);
    const a = {
      probabilities: Object.fromEntries(optionLabels.map((l, i) => [l, p[i]])),
      confidence: conf,
      predictionSet,
      abstain: conf < (cal?.abstain_threshold?.[String(risk)] ?? 0),
      unbound: physics.nearest[r] > (cal?.unbound_threshold ?? Infinity),
      settleSteps: physics.stepsUsed[r],
      energy: -bestLogit,
    };
    if (adapterNames) {
      const rt = routes?.[r] ?? -1;
      a.adapter = rt >= 0 ? (adapterNames[rt] ?? null) : null;
      a.gate = gates?.[r]?.length ? Math.max(...gates[r]) : 0;
    }
    if (qtype === "choice") {
      a.type = "choice";
      a.choice = optionLabels[best];
      a.index = best;
    } else if (qtype === "score") {
      a.type = "score";
      a.level = best;
      a.score = p.reduce((acc, pj, j) => acc + pj * j, 0);
    } else {
      a.type = "noul";
      a.noul = p[1];
    }
    answers.push(a);
  });
  return answers;
}

export function vegaOptionLabels(questions) {
  return questions.map((q) => {
    if (q.type === "noul") return [...q.options];
    if (q.type === "score") return q.options.map((_, i) => i);
    return [...q.options];
  });
}
