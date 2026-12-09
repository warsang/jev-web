import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { AutoTokenizer } from "@huggingface/transformers";
import * as ort from "onnxruntime-web";

const MODEL = "Ajeet-001/embeddinggemma2-decision-router";
const REVISION = "9809b3bc520b57f29e1c2e2df74f794708796337";
const CACHE = fileURLToPath(new URL("./.cache/", import.meta.url));
const FIXTURE = fileURLToPath(new URL("../../test/fixtures/gemmarouter-protocol.json", import.meta.url));

const TEMPERATURE = 0.05;
const OPTION_WEIGHT = 0.15;
const NULL_THRESHOLD = 0.58;
const NULL_REGEX =
  /\b(oos|out of scope|none of the listed|none of the above|cannot_answer|cannot answer|unanswerable|abstain|unknown)\b/i;

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("../../node_modules/onnxruntime-web/dist/", import.meta.url).href;

async function download(relative) {
  const target = join(CACHE, relative);
  if (existsSync(target) && statSync(target).size > 0) return target;
  mkdirSync(dirname(target), { recursive: true });
  const url = `https://huggingface.co/${MODEL}/resolve/${REVISION}/${relative}`;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} -> HTTP ${response.status}`);
  writeFileSync(target, Buffer.from(await response.arrayBuffer()));
  return target;
}

function textOf(value) {
  return typeof value === "string" ? value : JSON.stringify(value);
}

function stateText(state) {
  if (state === "" || state === null || state === undefined) return "(empty)";
  if (typeof state === "string") return state;
  if (Array.isArray(state)) return state.length === 0 ? "(empty)" : JSON.stringify(state);
  if (typeof state === "object") {
    return Object.keys(state).length === 0 ? "(empty)" : JSON.stringify(state);
  }
  return JSON.stringify(state);
}

function queryText(state, question) {
  const raw = question.instructions ?? "";
  const instructions = typeof raw === "string" ? raw : JSON.stringify(raw);
  return `task: classification | query: State: ${stateText(state)}\nQuestion: ${instructions}`;
}

function optionText(key, description) {
  const body = description === null || description === undefined || description === ""
    ? String(key)
    : `${key}: ${textOf(description)}`;
  return `title: none | text: ${body}`;
}

function criteriaText(criteria) {
  const value = criteria ?? {};
  return typeof value === "string" ? value : JSON.stringify(value);
}

function questionTexts(question) {
  if (question.type === "noul") {
    const criteria = criteriaText(question.criteria);
    return {
      keys: ["false", "true"],
      descriptions: [null, null],
      optionTexts: [
        `title: none | text: False / No: does not match (${criteria})`,
        `title: none | text: True / Yes: matches (${criteria})`,
      ],
    };
  }
  const keys = question.options.map(String);
  const descriptions = question.type === "choice"
    ? keys.map((key) => question.criteria?.[key] ?? null)
    : keys.map(() => null);
  return {
    keys,
    descriptions,
    optionTexts: keys.map((key, i) => optionText(key, descriptions[i])),
  };
}

function dot(a, b) {
  let total = 0;
  for (let i = 0; i < a.length; i++) total += a[i] * b[i];
  return total;
}

function argmax(values) {
  let best = -1;
  let bestValue = -Infinity;
  for (let i = 0; i < values.length; i++) {
    if (best === -1 || values[i] > bestValue) {
      best = i;
      bestValue = values[i];
    }
  }
  return best;
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map((value) => Math.exp(value - max));
  const sum = exps.reduce((total, value) => total + value, 0);
  return exps.map((value) => value / sum);
}

function applyGate(keys, descriptions, sims, logits) {
  const out = [...logits];
  if (sims.length <= 2) return out;
  const nullIndices = [];
  keys.forEach((key, i) => {
    if (NULL_REGEX.test(String(key))
      || (descriptions[i] !== null && descriptions[i] !== undefined
        && NULL_REGEX.test(String(descriptions[i])))) {
      nullIndices.push(i);
    }
  });
  if (nullIndices.length === 0) return out;
  const inScope = sims.filter((_, i) => !nullIndices.includes(i));
  if (inScope.length === 0) return out;
  const sMax = Math.max(...inScope);
  const sorted = [...inScope].sort((a, b) => b - a);
  const sSecond = sorted.length > 1 ? sorted[1] : sMax;
  const gateScore = sMax + 0.35 * (sMax - sSecond);
  const nullBoost = (NULL_THRESHOLD - gateScore) / TEMPERATURE;
  const target = sMax / TEMPERATURE + nullBoost;
  for (const i of nullIndices) out[i] = target;
  return out;
}

function buildAnswer(question, keys, probabilities, nullProbability) {
  const best = argmax(probabilities);
  const confidence = Math.max(...probabilities);
  if (question.type === "noul") {
    const pTrue = probabilities[keys.indexOf("true")];
    const pFalse = probabilities[keys.indexOf("false")];
    return {
      type: "noul",
      noul: pTrue,
      probabilities: {
        [question.options[0]]: pFalse,
        [question.options[1]]: pTrue,
      },
      confidence,
    };
  }
  if (question.type === "score") {
    return {
      type: "score",
      score: probabilities.reduce((total, value, level) => total + value * level, 0),
      level: best,
      probabilities: Object.fromEntries(
        question.options.map((label, level) => [label, probabilities[level]])),
      confidence,
    };
  }
  const choice = keys[best];
  return {
    type: "choice",
    choice,
    index: question.options.indexOf(choice),
    probabilities: Object.fromEntries(
      question.options.map((label, level) => [label, probabilities[level]])),
    confidence,
    nullProbability,
  };
}

const CASES = [
  {
    name: "choice-3",
    state: "My new card still has not arrived after two weeks.",
    questions: [{
      id: "intent",
      type: "choice",
      instructions: "Which intent does this message have?",
      options: ["card arrival", "lost or stolen card", "exchange rate"],
      criteria: {
        "card arrival": "Where is my card? It has not arrived yet.",
        "lost or stolen card": "I lost my card or it was stolen.",
        "exchange rate": null,
      },
    }],
  },
  {
    name: "noul",
    state: "I was charged twice for the same order and I want my money back.",
    questions: [{
      id: "refund",
      type: "noul",
      instructions: "Is the customer asking for a refund?",
      options: ["no", "yes"],
      criteria: {
        no: "The message is unrelated to refunds.",
        yes: "The message asks for money to be returned.",
      },
    }],
  },
  {
    name: "score",
    state: "Our checkout is down and customers cannot pay.",
    questions: [{
      id: "urgency",
      type: "score",
      instructions: "How urgent is this request?",
      options: ["Routine", "Soon", "Today"],
    }],
  },
  {
    name: "abstain",
    state: "Write me a short poem about the ocean.",
    questions: [{
      id: "route",
      type: "choice",
      instructions: "Which team should handle this?",
      options: ["billing", "engineering", "none of the above"],
      criteria: {
        billing: "Payments, refunds and charges",
        engineering: "Bugs and outages",
        "none of the above": "No listed team fits the request",
      },
    }],
  },
  {
    name: "empty-state",
    state: {},
    questions: [{
      id: "color",
      type: "choice",
      instructions: "Which color is named?",
      options: ["red", "blue"],
      criteria: { red: "The color red", blue: null },
    }],
  },
  {
    name: "unicode",
    state: { customer: "Jörg Müller", message: "Ich brauche Hilfe mit meiner Karte – 返金してください ✓" },
    questions: [{
      id: "language",
      type: "choice",
      instructions: "Is the customer writing in German?",
      options: ["nein", "ja"],
      criteria: { nein: "The message is not German.", ja: "Die Nachricht ist auf Deutsch." },
    }],
  },
  {
    name: "over-long",
    state: "word ".repeat(3000),
    questions: [{
      id: "choice",
      type: "choice",
      instructions: "Which intent does this message have?",
      options: ["alpha", "beta"],
      criteria: { alpha: "First intent.", beta: "Second intent." },
    }],
  },
];

async function main() {
  const tokenizerDir = CACHE;
  await download("tokenizer.json");
  await download("tokenizer_config.json");
  await download("config.json");
  await download("onnx/router_onnx_config.json");
  await download("onnx/encoder_int8.onnx");
  await download("onnx/decision_head_int8.onnx");

  const tokenizer = await AutoTokenizer.from_pretrained(tokenizerDir);
  const padTokenId = Number(tokenizer.pad_token_id) || 0;
  const config = JSON.parse(
    readFileSync(join(CACHE, "onnx", "router_onnx_config.json"), "utf8"));

  const textEntries = new Map();
  const ensureText = (text) => {
    if (textEntries.has(text)) return textEntries.get(text);
    const encoded = tokenizer(text, { add_special_tokens: true, truncation: false });
    const entry = {
      text,
      ids: Array.from(encoded.input_ids.data, Number),
      embedding: null,
    };
    textEntries.set(text, entry);
    return entry;
  };

  const prepared = CASES.map((caseDef) => ({
    caseDef,
    questions: caseDef.questions.map((question) => {
      const { keys, descriptions, optionTexts: options } = questionTexts(question);
      const query = queryText(caseDef.state, question);
      const queryEntry = ensureText(query);
      const optionEntries = options.map((text) => ensureText(text));
      return {
        question, keys, descriptions,
        queryText: query,
        optionTexts: options,
        queryEntry,
        optionEntries,
      };
    }),
  }));

  const encoder = await ort.InferenceSession.create(
    readFileSync(join(CACHE, "onnx", "encoder_int8.onnx")),
    { executionProviders: ["wasm"] });
  const head = await ort.InferenceSession.create(
    readFileSync(join(CACHE, "onnx", "decision_head_int8.onnx")),
    { executionProviders: ["wasm"] });

  for (const item of prepared) {
    if (item.caseDef.name === "over-long") continue;
    for (const q of item.questions) {
      for (const entry of [q.queryEntry, ...q.optionEntries]) {
        if (entry.ids.length > config.max_seq_length) {
          throw new Error(`${item.caseDef.name}: unexpected over-long input`);
        }
      }
    }
  }

  const uniqueTexts = [...textEntries.values()].filter((entry) => entry.ids.length <= 2048);
  const batchSize = 8;
  for (let offset = 0; offset < uniqueTexts.length; offset += batchSize) {
    const batch = uniqueTexts.slice(offset, offset + batchSize);
    const width = Math.max(...batch.map((entry) => entry.ids.length));
    const length = batch.length;
    const ids = new BigInt64Array(length * width);
    const mask = new BigInt64Array(length * width);
    batch.forEach((entry, row) => {
      entry.ids.forEach((id, t) => {
        ids[row * width + t] = BigInt(id);
        mask[row * width + t] = 1n;
      });
    });
    const out = await encoder.run({
      input_ids: new ort.Tensor("int64", ids, [length, width]),
      attention_mask: new ort.Tensor("int64", mask, [length, width]),
    });
    const embeddings = out.embeddings;
    batch.forEach((entry, row) => {
      entry.embedding = Array.from(
        embeddings.data.subarray(row * 768, (row + 1) * 768), Number);
    });
  }

  const cases = [];
  for (const item of prepared) {
    if (item.caseDef.name === "over-long") {
      const q = item.questions[0];
      cases.push({
        name: item.caseDef.name,
        state: item.caseDef.state,
        questionDefs: item.caseDef.questions,
        overLong: true,
        questions: [{
          type: q.question.type,
          queryText: q.queryText,
          optionTexts: q.optionTexts,
          tokens: q.queryEntry.ids.length,
          answer: null,
        }],
      });
      continue;
    }
    const questions = [];
    for (const q of item.questions) {
      const queryEmbedding = q.queryEntry.embedding;
      const optionEmbeddings = q.optionEntries.map((entry) => entry.embedding);
      const sims = optionEmbeddings.map((embedding) => dot(queryEmbedding, embedding));
      const headOut = q.optionEntries.length <= 16
        ? await head.run({
          query_emb: new ort.Tensor(
            "float32", Float32Array.from(queryEmbedding), [1, 768]),
          option_embs: new ort.Tensor(
            "float32", Float32Array.from(optionEmbeddings.flat()), [1, q.optionEntries.length, 768]),
        })
        : null;
      const headChoiceLogits = headOut
        ? Array.from(headOut.choice_logits.data, Number)
        : null;
      const logits = sims.map((sim, i) => sim / TEMPERATURE
        + (headChoiceLogits ? OPTION_WEIGHT * headChoiceLogits[i] : 0));
      const gatedLogits = applyGate(q.keys, q.descriptions, sims, logits);
      const probabilities = softmax(gatedLogits);
      const nullProbability = headOut
        ? Number(headOut.null_probability.data[0])
        : null;
      questions.push({
        type: q.question.type,
        queryText: q.queryText,
        optionTexts: q.optionTexts,
        keys: q.keys,
        descriptions: q.descriptions,
        sims,
        head: headOut
          ? {
            choiceLogits: headChoiceLogits,
            nullLogits: Array.from(headOut.null_logits.data, Number),
            probabilities: Array.from(headOut.probabilities.data, Number),
            nullProbability,
          }
          : null,
        logits,
        gatedLogits,
        probabilities,
        answer: buildAnswer(q.question, q.keys, probabilities, nullProbability),
      });
    }
    cases.push({
      name: item.caseDef.name,
      state: item.caseDef.state,
      questionDefs: item.caseDef.questions,
      overLong: false,
      questions,
    });
  }

  const fixture = {
    model: MODEL,
    revision: REVISION,
    config,
    tokenizer: { padTokenId },
    texts: [...textEntries.values()],
    cases,
  };
  writeFileSync(FIXTURE, `${JSON.stringify(fixture, null, 1)}\n`);
  console.log("wrote", FIXTURE);
  console.log("texts:", textEntries.size, "cases:", cases.length);
  for (const c of cases) {
    console.log(`  ${c.name}: ${c.questions.length} questions`);
  }
}

await main();
