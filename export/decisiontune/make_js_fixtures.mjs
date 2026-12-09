import { createHash } from "node:crypto";
import { createWriteStream, createReadStream } from "node:fs";
import { mkdir, rename, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";

const REPO = dirname(dirname(dirname(fileURLToPath(import.meta.url))));
const MODEL = "decision-tune/decisiontune-1.0";
const REVISION = "fc8bed9a4f8e0f64f2769e761e036b2ae555f78d";
const MAX_LEN = 8192;
const SPECIAL = ["[MASK]", "[CLS]", "[SEP]", "[PAD]", "[UNK]"];
const MODEL_DIR = process.env.DECISIONTUNE_MODEL_DIR
  ?? join(tmpdir(), "decisiontune-fixtures", "model");
const PROTOCOL_ONLY = process.argv.includes("--protocol-only");

const FILES = {
  "config.json": 2048,
  "tokenizer.json": 3583228,
  "tokenizer_config.json": 351,
  "onnx/model.onnx": 1579877218,
};

const urlFor = (path) =>
  `https://huggingface.co/${MODEL}/resolve/${REVISION}/${path}`;

async function fileSize(path) {
  try {
    return (await stat(path)).size;
  } catch {
    return -1;
  }
}

async function download(path, size) {
  const target = join(MODEL_DIR, path);
  if (await fileSize(target) === size) {
    console.log(`cached ${path} (${size} bytes)`);
    return target;
  }
  await mkdir(dirname(target), { recursive: true });
  const partial = `${target}.part`;
  console.log(`downloading ${path} (${size} bytes)`);
  const res = await fetch(urlFor(path));
  if (!res.ok) throw new Error(`download ${path} failed: HTTP ${res.status}`);
  let received = 0;
  let nextReport = 0;
  const body = res.body.pipeThrough(new TransformStream({
    transform(chunk, controller) {
      received += chunk.length;
      if (received >= nextReport) {
        console.log(`  ${path}: ${(received / 1e6).toFixed(1)} MB`);
        nextReport = received + 200e6;
      }
      controller.enqueue(chunk);
    },
  }));
  await pipeline(Readable.fromWeb(body), createWriteStream(partial));
  const got = await fileSize(partial);
  if (got !== size) throw new Error(`${path}: expected ${size} bytes, got ${got}`);
  await rename(partial, target);
  console.log(`downloaded ${path}`);
  return target;
}

async function sha256(path) {
  const hash = createHash("sha256");
  await pipeline(createReadStream(path), hash);
  return hash.digest("hex");
}

function clean(text) {
  let out = String(text ?? "");
  for (const token of SPECIAL) out = out.split(token).join(" ");
  return out;
}

function compact(value) {
  return JSON.stringify(value) ?? "null";
}

function asText(value) {
  return typeof value === "string" ? value : compact(value);
}

function stateText(state) {
  if (state === null || state === undefined) return "";
  if (typeof state === "string") return state;
  if (typeof state === "object" && !Array.isArray(state)) {
    return Object.entries(state)
      .map(([key, value]) =>
        `${key}: ${typeof value === "string" ? value : compact(value)}`)
      .join(" | ");
  }
  return compact(state);
}

function optionText(key, description) {
  if (typeof description === "string" && description.trim()) return description;
  if (description !== null && description !== undefined && description !== "") {
    return compact(description);
  }
  return String(key).replaceAll("_", " ");
}

function optionTexts(definition) {
  if (definition.type === "noul") {
    return [definition.options[1], definition.options[0]];
  }
  if (definition.type === "choice") {
    const criteria = definition.criteria ?? {};
    return definition.options.map((label) => optionText(label, criteria[label] ?? null));
  }
  return definition.options.map((level) => optionText(level, level));
}

function softmax(logits) {
  const top = Math.max(...logits);
  const weights = logits.map((v) => Math.exp(v - top));
  const total = weights.reduce((a, b) => a + b, 0);
  return weights.map((w) => w / total);
}

function round(value) {
  return Number(Number(value).toFixed(8));
}

function referenceAnswer(definition, probs) {
  const best = probs.indexOf(Math.max(...probs));
  if (definition.type === "choice") {
    return {
      type: "choice",
      choice: definition.options[best],
      index: best,
      probabilities: Object.fromEntries(
        definition.options.map((label, j) => [label, round(probs[j])])),
      confidence: round(probs[best]),
    };
  }
  if (definition.type === "noul") {
    const [noLabel, yesLabel] = definition.options;
    return {
      type: "noul",
      noul: round(probs[0]),
      probabilities: { [noLabel]: round(probs[1]), [yesLabel]: round(probs[0]) },
      confidence: round(Math.max(...probs)),
    };
  }
  return {
    type: "score",
    score: round(probs.reduce((acc, p, j) => acc + p * j, 0)),
    level: best,
    legend: Object.fromEntries(definition.options.map((label, j) => [String(j), label])),
    probabilities: Object.fromEntries(probs.map((p, j) => [String(j), round(p)])),
    confidence: round(probs[best]),
  };
}

const CASES = [
  {
    name: "choice-3",
    state: "The order arrived broken.",
    definition: {
      type: "choice",
      instructions: "Which team should handle this customer message?",
      options: ["billing", "shipping", "tech"],
      criteria: {
        billing: "Billing: charges, refunds, invoices",
        shipping: "Shipping: delivery, lost or damaged packages",
        tech: "Tech support: bugs, crashes, login problems",
      },
    },
  },
  {
    name: "noul",
    state: "The order arrived broken. I want my money back.",
    definition: {
      type: "noul",
      instructions: "Is the customer asking for a refund?",
      options: ["no", "yes"],
    },
  },
  {
    name: "score-5",
    state: "The payment page shows an error and the customer cannot finish checkout.",
    definition: {
      type: "score",
      instructions: "How urgent is this request?",
      options: ["No urgency", "Low", "Medium", "High", "Critical"],
    },
  },
  {
    name: "object-state",
    state: {
      order: 42,
      product: "blender",
      note: "gift card was used",
      tags: ["gift", "broken"],
      refund: true,
      amount: 12.5,
    },
    definition: {
      type: "choice",
      instructions: "How was it paid?",
      options: ["gift card", "card", "cash"],
      criteria: {
        "gift card": "Store gift card",
        card: "Credit or debit card",
        cash: null,
      },
    },
  },
  {
    name: "special-tokens",
    state: "Report [MASK] says [CLS] the [SEP] package [PAD] arrived [UNK] broken.",
    definition: {
      type: "choice",
      instructions: "What [MASK] should [CLS] we do?",
      options: ["replace_item", "refund"],
      criteria: {
        replace_item: null,
        refund: "Refund [SEP] the order",
      },
    },
  },
];

const OVER_LONG_REPEAT = 9000;
const OVER_LONG_WORD = "filler ";

async function main() {
  for (const [path, size] of Object.entries(FILES)) await download(path, size);

  const { AutoTokenizer } = await import("@huggingface/transformers");
  const tok = await AutoTokenizer.from_pretrained(MODEL_DIR, {
    progress_callback: () => {},
  });
  const encodeRaw = (text) =>
    Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number);
  const ids = {
    cls: tok.convert_tokens_to_ids("[CLS]"),
    sep: tok.convert_tokens_to_ids("[SEP]"),
    mask: tok.convert_tokens_to_ids("[MASK]"),
  };
  for (const [name, id] of Object.entries(ids)) {
    if (!Number.isInteger(id) || id < 0) {
      throw new Error(`tokenizer did not resolve ${name}: ${id}`);
    }
  }

  const pieces = [];
  const seen = new Set();
  const encode = (text) => {
    const out = encodeRaw(text);
    if (!seen.has(text)) {
      seen.add(text);
      pieces.push([text, out]);
    }
    return out;
  };

  function layout(state, definition, encodeFn = encode) {
    const options = optionTexts(definition);
    const instructionIds = encodeFn(clean(asText(definition.instructions)));
    const sequence = [ids.cls, ...instructionIds, ids.sep];
    const positions = [];
    for (const text of options) {
      positions.push(sequence.length);
      sequence.push(ids.mask, ...encodeFn(clean(text)));
    }
    sequence.push(ids.sep, ...encodeFn(clean(stateText(state))), ids.sep);
    return { ids: sequence, positions, optionTexts: options };
  }

  const overLongState = OVER_LONG_WORD.repeat(OVER_LONG_REPEAT);
  const overLong = layout(overLongState, {
    type: "choice",
    instructions: "Which team should handle this?",
    options: ["billing", "shipping"],
    criteria: {},
  }, encodeRaw);
  if (overLong.ids.length <= MAX_LEN) {
    throw new Error(`over-long case is only ${overLong.ids.length} tokens`);
  }

  let session = null;
  let ort = null;
  if (!PROTOCOL_ONLY) {
    try {
      ort = await import("onnxruntime-node");
      session = await ort.InferenceSession.create(join(MODEL_DIR, "onnx", "model.onnx"), {
        executionProviders: ["cpu"],
        graphOptimizationLevel: "all",
      });
    } catch (error) {
      console.error("onnxruntime-node could not load the graph:", error?.message ?? error);
      session = null;
    }
  }

  const cases = [];
  for (const item of CASES) {
    const encoded = layout(item.state, item.definition);
    const record = {
      name: item.name,
      state: item.state,
      questionDefs: [item.definition],
      stateText: stateText(item.state),
      optionTexts: encoded.optionTexts,
      instructions: asText(item.definition.instructions),
      ids: encoded.ids,
      positions: encoded.positions,
      length: encoded.ids.length,
      logits: null,
      probabilities: null,
      answers: null,
    };
    if (session && ort) {
      const t0 = performance.now();
      const out = await session.run({
        input_ids: new ort.Tensor(
          "int64", BigInt64Array.from(encoded.ids, BigInt), [1, encoded.ids.length]),
        attention_mask: new ort.Tensor(
          "int64", BigInt64Array.from(encoded.ids.map(() => 1), BigInt),
          [1, encoded.ids.length]),
        positions: new ort.Tensor(
          "int64", BigInt64Array.from(encoded.positions, BigInt),
          [encoded.positions.length]),
      });
      const logits = out.logits ?? out[Object.keys(out)[0]];
      const row = Array.from(logits.data, Number);
      record.logits = row.map(round);
      record.logitsShape = logits.dims;
      record.probabilities = softmax(row).map(round);
      record.answers = [referenceAnswer(item.definition, softmax(row))];
      record.runMs = Math.round(performance.now() - t0);
      console.log(`${item.name}: ${encoded.ids.length} tokens, ` +
        `${row.length} logits, ${record.runMs} ms`);
    }
    cases.push(record);
  }

  const provenance = {
    generator: "export/decisiontune/make_js_fixtures.mjs",
    tokenizer: "@huggingface/transformers AutoTokenizer",
    revision: REVISION,
    model: MODEL,
    mode: session ? "graph" : "protocol-only",
    created: new Date().toISOString(),
    files: {
      "config.json": await sha256(join(MODEL_DIR, "config.json")),
      "tokenizer.json": await sha256(join(MODEL_DIR, "tokenizer.json")),
      "onnx/model.onnx": await sha256(join(MODEL_DIR, "onnx", "model.onnx")),
    },
  };
  if (session && ort) provenance.runtime = `onnxruntime-node ${ort.env?.versions?.node ?? ""}`.trim();

  const fixture = {
    family: "decisiontune",
    model: MODEL,
    revision: REVISION,
    file: "onnx/model.onnx",
    maxLen: MAX_LEN,
    specialTokens: ids,
    provenance,
    pieces,
    overLong: {
      repeat: OVER_LONG_REPEAT,
      word: OVER_LONG_WORD,
      instructions: "Which team should handle this?",
      options: ["billing", "shipping"],
      length: overLong.ids.length,
      positions: overLong.positions,
      maxLen: MAX_LEN,
    },
    cases,
  };
  const target = join(REPO, "test", "fixtures", "decisiontune-protocol.json");
  await writeFile(target, `${JSON.stringify(fixture, null, 1)}\n`, "utf8");
  console.log(`wrote ${target}`);
  console.log(`pieces: ${pieces.length}, cases: ${cases.length}`);
  if (!session) {
    console.error("graph logits were NOT recorded (protocol-only fixture)");
    process.exitCode = 2;
  }
}

await main().catch(async (error) => {
  console.error(error);
  await rm(join(MODEL_DIR, "onnx", "model.onnx.part"), { force: true });
  process.exitCode = 1;
});
