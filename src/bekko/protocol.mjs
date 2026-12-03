import { softmaxWithTemperature } from "../answers.mjs";
import { argmax } from "../util.mjs";
import { BEKKO_NOUL_DESCRIPTIONS } from "./constants.mjs";

export function renderBekkoContent(content) {
  if (typeof content === "string") return content.trim();
  return JSON.stringify(content);
}

export function renderBekkoRequest(question, stateText) {
  const instruction = renderBekkoContent(question.instructions);
  const kind = question.type;
  if (kind === "choice") {
    const criteria = question.criteria ?? {};
    const candidates = question.options.map((label) => {
      const desc = String(criteria[label] ?? label);
      return { id: label, text: `Candidate: ${label}: ${desc}` };
    });
    return {
      task: "choice",
      instruction,
      state: JSON.stringify(stateText),
      layout: "instruction_state",
      candidates,
      labels: [...question.options],
      kind,
    };
  }
  if (kind === "noul") {
    const criteria = question.criteria ?? {};
    const yesDesc = String(criteria.true ?? criteria.yes ?? BEKKO_NOUL_DESCRIPTIONS.true);
    const noDesc = String(criteria.false ?? criteria.no ?? BEKKO_NOUL_DESCRIPTIONS.false);
    return {
      task: "noul",
      instruction,
      state: JSON.stringify({ noul: { yes: yesDesc, no: noDesc }, state: stateText }),
      layout: "instruction_state",
      candidates: [
        { id: "true", text: `Candidate: true: ${yesDesc}` },
        { id: "false", text: `Candidate: false: ${noDesc}` },
      ],
      labels: [question.options[1], question.options[0]],
      kind,
    };
  }
  if (kind === "score") {
    const candidates = question.options.map((rubric, i) => ({
      id: String(i),
      text: `Candidate: ${i}: ${rubric}`,
      value: i,
    }));
    return {
      task: "score",
      instruction,
      state: JSON.stringify(stateText),
      layout: "instruction_state",
      candidates,
      labels: question.options.map((_, i) => String(i)),
      kind,
    };
  }
  throw new TypeError(`bekko: unsupported question type ${question.type}`);
}

export function tokenizeBekkoRequest(request, encode, manifest, system = "") {
  const max = manifest.query_length;
  const systemIds = encode(system.trim() ? `${system}\n\n` : "").slice(0, max);
  const instructionIds = encode(request.instruction).slice(0, max);
  const stateIds = encode(request.state).slice(0, max);
  const im = encode("Instruction: ");
  const sm = encode("State: ");
  const sep = encode("\n");
  const budget = max - 2 - systemIds.length - im.length - sm.length - sep.length;
  if (budget < 2) {
    throw new RangeError("bekko: system prompt leaves fewer than two content tokens");
  }
  let ni = Math.min(instructionIds.length, Math.ceil(budget / 2));
  let ns = Math.min(stateIds.length, Math.floor(budget / 2));
  ni += Math.min(instructionIds.length - ni, budget - ni - ns);
  ns += Math.min(stateIds.length - ns, budget - ni - ns);
  const truncated = ni < instructionIds.length || ns < stateIds.length;
  const docTokenIds = request.candidates.map((c) => encode(c.text));
  const docBudget = Math.max(0, Number(manifest.document_length ?? 0) - 1);
  const docsTruncated = docTokenIds.some((ids) => ids.length > docBudget);
  const ins = [...im, ...instructionIds.slice(0, ni)];
  const ctx = [...sm, ...stateIds.slice(0, ns)];
  const body = request.layout === "state_instruction"
    ? [...ctx, ...sep, ...ins]
    : [...ins, ...sep, ...ctx];
  return {
    prefixIds: [manifest.cls_token_id, ...systemIds, ...body, manifest.sep_token_id],
    docIds: docTokenIds.map((ids) => [...ids.slice(0, docBudget), manifest.sep_token_id]),
    truncated: truncated || docsTruncated,
  };
}

export function collateBekkoDocs(prefixIds, docIds, manifest, ort) {
  const pad = BigInt(manifest.pad_token_id);
  const width = Math.max(...docIds.map((row) => row.length));
  const ids = new BigInt64Array(docIds.length * width).fill(pad);
  const mask = new Uint8Array(ids.length);
  docIds.forEach((row, i) => row.forEach((id, j) => {
    ids[i * width + j] = BigInt(id);
    mask[i * width + j] = 1;
  }));
  const pIds = new BigInt64Array(prefixIds.length);
  const pMask = new Uint8Array(prefixIds.length);
  prefixIds.forEach((id, j) => { pIds[j] = BigInt(id); pMask[j] = 1; });
  return {
    prefix_ids: new ort.Tensor("int64", pIds, [1, prefixIds.length]),
    prefix_mask: new ort.Tensor("bool", pMask, [1, prefixIds.length]),
    doc_ids: new ort.Tensor("int64", ids, [docIds.length, width]),
    doc_mask: new ort.Tensor("bool", mask, [docIds.length, width]),
    owners: new ort.Tensor("int64", new BigInt64Array(docIds.length), [docIds.length]),
  };
}

export function bekkoSoftmax(logits) {
  if (!Array.isArray(logits) || logits.length === 0) {
    throw new TypeError("bekkoSoftmax: logits must be a non-empty array");
  }
  return softmaxWithTemperature(logits, 1);
}

function bekkoChoiceAnswer(request, probs, probabilities, best) {
  return {
    type: "choice",
    choice: request.labels[best],
    index: best,
    probabilities,
    confidence: Math.max(...probs),
  };
}

function bekkoNoulAnswer(request, probs, probabilities) {
  const yes = probs[request.candidates.findIndex((c) => c.id === "true")];
  const [yesLabel, noLabel] = request.labels;
  return {
    type: "noul",
    noul: yes,
    probabilities: { [noLabel]: 1 - yes, [yesLabel]: yes },
    confidence: Math.max(yes, 1 - yes),
  };
}

function bekkoScoreAnswer(request, probs, probabilities, best) {
  const values = request.candidates.map((c) => c.value);
  const score = probs.reduce((acc, p, i) => acc + p * values[i], 0);
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  return {
    type: "score",
    score,
    level: best,
    normalizedScore: hi === lo ? 0 : (score - lo) / (hi - lo),
    probabilities,
    confidence: Math.max(...probs),
  };
}

export function bekkoAnswerFromLogits({ logits, task, request }) {
  const probs = bekkoSoftmax(Array.from(logits, Number));
  if (probs.length !== request.candidates.length) {
    throw new TypeError(
      `bekko: got ${probs.length} logits for ${request.candidates.length} candidates`);
  }
  const probabilities = Object.fromEntries(request.labels.map((label, i) => [label, probs[i]]));
  const best = argmax(probs);
  if (task === "choice") return bekkoChoiceAnswer(request, probs, probabilities, best);
  if (task === "noul") return bekkoNoulAnswer(request, probs, probabilities);
  return bekkoScoreAnswer(request, probs, probabilities, best);
}
