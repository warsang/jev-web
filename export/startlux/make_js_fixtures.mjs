import { createWriteStream, existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, sep } from "node:path";
import { tmpdir } from "node:os";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath, pathToFileURL } from "node:url";

import { AutoTokenizer } from "@huggingface/transformers";
import * as ort from "onnxruntime-web";

import { normalizeQuestions } from "../../src/questions.mjs";
import { buildStartLuxPrompt, startLuxAnswers, startLuxQuestionDef, startLuxWideChoice } from "../../src/startlux.mjs";
import {
  STARTLUX_DECISION_CONFIG_FILE, STARTLUX_DEFAULT_FILE, STARTLUX_DEFAULT_MODEL,
  STARTLUX_DEFAULT_REVISION, STARTLUX_MAX_OPTIONS, STARTLUX_MODEL_CONFIG_FILE,
  STARTLUX_TEMPERATURES, STARTLUX_WIDE_CHOICE,
} from "../../src/startlux/constants.mjs";
import { startLuxCombineWide, startLuxWideGroups } from "../../src/startlux/protocol.mjs";

const ROOT = dirname(dirname(dirname(fileURLToPath(import.meta.url))));
const CACHE = join(ROOT, "export", "startlux", ".cache");
const FIXTURES = join(ROOT, "test", "fixtures");
const MODEL = STARTLUX_DEFAULT_MODEL;
const REVISION = STARTLUX_DEFAULT_REVISION;
const SPACE = "QCTech/StartLux-Decision-0.8B-Demo";
const REFERENCE_URL = `https://huggingface.co/spaces/${SPACE}/raw/main/startlux.js`;

const hf = (path) => `https://huggingface.co/${MODEL}/resolve/${REVISION}/${path}`;

async function download(url, destination) {
  if (existsSync(destination) && statSync(destination).size > 0) {
    process.stdout.write(`cache hit ${destination}\n`);
    return destination;
  }
  process.stdout.write(`download ${url}\n`);
  const response = await fetch(url);
  if (!response.ok) throw new Error(`fetch ${url} failed (HTTP ${response.status})`);
  mkdirSync(dirname(destination), { recursive: true });
  const temporary = `${destination}.part`;
  await pipeline(Readable.fromWeb(response.body), createWriteStream(temporary));
  renameSync(temporary, destination);
  return destination;
}

async function loadReference() {
  const destination = join(tmpdir(), "startlux-reference-startlux.js");
  await download(REFERENCE_URL, destination);
  return import(pathToFileURL(destination).href);
}

const CASES = [
  {
    name: "choice-3",
    state: "The blender arrived cracked and the customer wants a refund. They paid by card.",
    questions: [{
      type: "choice",
      instructions: "Which team should handle this?",
      options: ["billing", "engineering", "other"],
      criteria: { billing: "Payments, refunds and charges", engineering: "Bugs and outages", other: null },
    }],
  },
  {
    name: "noul",
    state: "Customer: I was charged twice for order 4421 and I want my money back.",
    questions: [{ type: "noul", instructions: "Is this about billing?" }],
  },
  {
    name: "score-5",
    state: "Checkout is down, every payment fails and the on-call engineer is asleep.",
    questions: [{
      type: "score",
      instructions: "How urgent is this?",
      options: ["Routine", "Soon", "Today", "Immediately", "Drop everything"],
    }],
  },
  {
    name: "wide-choice",
    state: "A support ticket about a late delivery in the Berlin warehouse.",
    questions: [{
      type: "choice",
      instructions: "Which queue should take this ticket?",
      options: [
        "billing", "refunds", "chargebacks", "invoices", "tax", "subscriptions",
        "engineering", "outages", "bugs", "performance", "security", "releases",
        "logistics", "warehouse_a", "warehouse_b", "couriers", "customs", "returns",
        "sales", "enterprise", "partners", "quotes", "contracts", "renewals",
        "support", "triage", "escalations", "training", "documentation", "other",
      ],
      criteria: Object.fromEntries([
        "billing", "refunds", "chargebacks", "invoices", "tax", "subscriptions",
        "engineering", "outages", "bugs", "performance", "security", "releases",
        "logistics", "warehouse_a", "warehouse_b", "couriers", "customs", "returns",
        "sales", "enterprise", "partners", "quotes", "contracts", "renewals",
        "support", "triage", "escalations", "training", "documentation", "other",
      ].map((label, index) => [label, `Queue ${label} handles category ${index + 1}`])),
    }],
  },
  {
    name: "chinese",
    state: "客户说订单 12345 的搅拌机到货时已经破损，要求退款，并询问什么时候能到账。",
    questions: [{
      type: "choice",
      instructions: "这条消息应该由哪个团队处理？",
      options: ["账单", "工程", "其他"],
      criteria: { 账单: "付款、退款和收费", 工程: "缺陷和故障", 其他: null },
    }],
  },
  {
    name: "overlong",
    error: "RangeError",
    maxLen: 128,
    state: "Support log line with filler tokens to pad the state. ".repeat(60),
    questions: [{
      type: "choice",
      instructions: "Which team should handle this?",
      options: ["billing", "engineering", "other"],
      criteria: { billing: "Payments", engineering: "Bugs", other: null },
    }],
  },
];

function referenceSpec(question, criteria) {
  if (question.type === "score") {
    return { type: "score", instructions: question.instructions, criteria: question.options };
  }
  return { type: question.type, instructions: question.instructions, criteria };
}

function referenceRow(ref, state, question, criteria) {
  return ref.fromSystemone(state, referenceSpec(question, criteria));
}

function optionCriteria(question, keys) {
  if (question.type === "score") return question.options;
  if (Array.isArray(question.options) && question.type === "choice") {
    const source = question.criteria ?? {};
    return Object.fromEntries(keys.map((key) => [key, source[key] ?? null]));
  }
  return question.criteria;
}

function subsetDefinition(def, keys) {
  const byId = new Map(def.options.map((option) => [option.id, option]));
  return { ...def, options: keys.map((key) => byId.get(key)) };
}

function expectedAnswer(reference, state, question, criteria, probs, ids, wide) {
  if (wide) return reference.choiceAnswer(ids, probs);
  const row = referenceRow(reference, state, question, criteria);
  return reference.answer(row, probs, referenceSpec(question, criteria));
}

function assertClose(actual, expected, label) {
  if (Math.abs(actual - expected) > 1e-9) throw new Error(`${label}: ${actual} != ${expected}`);
}

async function main() {
  mkdirSync(CACHE, { recursive: true });
  mkdirSync(FIXTURES, { recursive: true });

  const decisionPath = await download(hf(STARTLUX_DECISION_CONFIG_FILE), join(CACHE, STARTLUX_DECISION_CONFIG_FILE));
  const modelConfigPath = await download(hf(STARTLUX_MODEL_CONFIG_FILE), join(CACHE, STARTLUX_MODEL_CONFIG_FILE));
  const modelPath = await download(hf(STARTLUX_DEFAULT_FILE), join(CACHE, "model_q4.onnx"));
  const dataPath = await download(hf(`${STARTLUX_DEFAULT_FILE}_data`), join(CACHE, "model_q4.onnx_data"));
  const reference = await loadReference();

  const decision = JSON.parse(readFileSync(decisionPath, "utf8"));
  const modelConfig = JSON.parse(readFileSync(modelConfigPath, "utf8"));
  const tok = await AutoTokenizer.from_pretrained(MODEL, { revision: REVISION, progress_callback: () => {} });
  const encode = (text) => Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);

  const letters = [..."ABCDEFGHIJKLMNOPQRSTUVWXYZ"];
  const letterIds = letters.map((letter) => {
    const ids = encode(letter);
    if (ids.length !== 1) throw new Error(`letter ${letter} is not one token`);
    return ids[0];
  });
  if (letterIds.join(",") !== decision.letter_token_ids.join(",")) {
    throw new Error(`tokenizer letter ids ${letterIds} differ from decision_config ${decision.letter_token_ids}`);
  }

  const temperatures = { ...STARTLUX_TEMPERATURES, ...decision.temperature_by_type };
  const wideConfig = { ...STARTLUX_WIDE_CHOICE, ...decision.wide_choice };
  const maxOptions = decision.max_options_per_pass ?? STARTLUX_MAX_OPTIONS;

  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = pathToFileURL(join(ROOT, "node_modules", "onnxruntime-web", "dist", sep)).href;
  const session = await ort.InferenceSession.create(readFileSync(modelPath), {
    executionProviders: ["wasm"],
    externalData: [{ path: "model_q4.onnx_data", data: readFileSync(dataPath) }],
  });

  async function forward(ids) {
    const input = new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]);
    const output = await session.run({ input_ids: input });
    const logits = output.letter_logits ?? output[Object.keys(output)[0]];
    if (logits.dims.length !== 2 || logits.dims[0] !== 1 || logits.dims[1] !== 26) {
      throw new Error(`unexpected letter_logits shape ${logits.dims}`);
    }
    return Array.from(logits.data, Number);
  }

  const pieces = new Map();
  function tokenize(text) {
    if (!pieces.has(text)) pieces.set(text, encode(text));
    return pieces.get(text);
  }

  const cases = [];
  for (const definition of CASES) {
    const questions = normalizeQuestions(definition.questions);
    const forwards = [];
    const probabilities = [];
    const answers = [];

    if (definition.error) {
      const [question] = questions;
      const prompt = buildStartLuxPrompt(definition.state, startLuxQuestionDef(question));
      const ids = tokenize(prompt);
      if (ids.length <= definition.maxLen) {
        throw new Error(`${definition.name}: prompt has ${ids.length} tokens, not over ${definition.maxLen}`);
      }
      cases.push({
        name: definition.name,
        state: definition.state,
        questions: definition.questions,
        maxLen: definition.maxLen,
        error: "RangeError",
        tokens: ids.length,
      });
      continue;
    }

    for (const question of questions) {
      const def = startLuxQuestionDef(question);
      const keys = def.options.map((option) => option.id);
      const criteria = optionCriteria(question, keys);
      const wide = question.type === "choice" && keys.length > maxOptions;
      let probs;
      if (wide) {
        const groups = startLuxWideGroups(keys, wideConfig.group);
        const groupProbs = [];
        for (const group of groups) {
          const subset = Object.fromEntries(group.map((key) => [key, criteria[key] ?? null]));
          const subsetDef = subsetDefinition(def, group);
          const prompt = buildStartLuxPrompt(definition.state, subsetDef);
          const referencePrompt = reference.promptText(reference.messages(
            referenceRow(reference, definition.state, question, subset)));
          if (prompt !== referencePrompt) throw new Error(`${definition.name}/${group.join(",")}: prompt differs from the reference`);
          const ids = tokenize(prompt);
          const logits = await forward(ids);
          const expectedProbs = reference.probabilities(logits.slice(0, group.length), temperatures.choice);
          forwards.push({ kind: "group", prompt, ids, logits, probs: expectedProbs });
          groupProbs.push(expectedProbs);
        }
        const knockout = startLuxWideChoice(keys, groupProbs, {
          group: wideConfig.group, keep: wideConfig.keep, maxOptions,
        });
        const finalDef = subsetDefinition(def, knockout.finalists);
        const finalCriteria = Object.fromEntries(knockout.finalists.map((key) => [key, criteria[key] ?? null]));
        const prompt = buildStartLuxPrompt(definition.state, finalDef);
        const referencePrompt = reference.promptText(reference.messages(
          referenceRow(reference, definition.state, question, finalCriteria)));
        if (prompt !== referencePrompt) throw new Error(`${definition.name}/final: prompt differs from the reference`);
        const ids = tokenize(prompt);
        const logits = await forward(ids);
        const finalProbs = reference.probabilities(logits.slice(0, knockout.finalists.length), temperatures.choice);
        forwards.push({ kind: "final", prompt, ids, logits, probs: finalProbs });
        const combined = startLuxCombineWide(knockout.first, knockout.finalists, finalProbs, wideConfig.residual);
        probs = keys.map((key) => combined[key]);
      } else {
        const prompt = buildStartLuxPrompt(definition.state, def);
        const referencePrompt = reference.promptText(reference.messages(
          referenceRow(reference, definition.state, question, criteria)));
        if (prompt !== referencePrompt) throw new Error(`${definition.name}: prompt differs from the reference`);
        const ids = tokenize(prompt);
        const logits = await forward(ids);
        probs = reference.probabilities(logits.slice(0, keys.length), temperatures[question.type]);
        forwards.push({ kind: "single", prompt, ids, logits, probs });
      }
      probabilities.push(probs);
      const expected = expectedAnswer(reference, definition.state, question, criteria, probs, keys, wide);
      const ours = startLuxAnswers({ probs: [probs], questions: [question] })[0];
      if (ours.type === "choice") {
        if (ours.choice !== expected.choice) throw new Error(`${definition.name}: choice ${ours.choice} != ${expected.choice}`);
      } else if (ours.type === "noul") {
        assertClose(ours.noul, expected.noul, `${definition.name}: noul`);
      } else {
        assertClose(ours.score, expected.score, `${definition.name}: score`);
      }
      answers.push(expected);
      process.stdout.write(`${definition.name}: ${keys.length} options, ${forwards.length} forward(s)\n`);
    }

    cases.push({
      name: definition.name,
      state: definition.state,
      questions: definition.questions,
      forwards,
      probabilities,
      answers,
    });
  }

  await session.release?.();

  const fixture = {
    model: MODEL,
    revision: REVISION,
    files: {
      graph: STARTLUX_DEFAULT_FILE,
      graphBytes: statSync(modelPath).size,
      externalData: `${STARTLUX_DEFAULT_FILE}_data`,
      externalDataBytes: statSync(dataPath).size,
    },
    reference: { space: SPACE, source: REFERENCE_URL },
    decisionConfig: decision,
    modelConfig: { max_position_embeddings: modelConfig.text_config.max_position_embeddings },
    defaults: { temperatures, maxOptions, wide: wideConfig },
    letters: { chars: letters, tokenIds: letterIds },
    pieces: [...pieces.entries()],
    cases,
  };
  const path = join(FIXTURES, "startlux-protocol.json");
  writeFileSync(path, JSON.stringify(fixture));
  process.stdout.write(`wrote ${path}\n`);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
