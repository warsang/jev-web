import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

import { softmaxWithTemperature } from "../src/answers.mjs";
import { normalizeQuestions, QUESTION_TYPES } from "../src/questions.mjs";
import { buildDecisionInput, DecisionInputTooLongError } from "../src/encode.mjs";
import { hfUrl } from "../src/util.mjs";

const SAFE = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._";
const MARKERS = { cls: 1, sep: 2, state: 3, question: 4, option: 5 };

function prng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function pick(random, values) {
  return values[Math.floor(random() * values.length)];
}

function integer(random, min, max) {
  return min + Math.floor(random() * (max - min + 1));
}

function text(random, alphabet = SAFE, max = 12) {
  return Array.from({ length: integer(random, 0, max) }, () => pick(random, alphabet)).join("");
}

function nonEmptyText(random, alphabet = SAFE, max = 12) {
  return pick(random, alphabet) + text(random, alphabet, max);
}

function jsonValue(random, depth = 0) {
  const kind = integer(random, 0, depth > 2 ? 3 : 6);
  if (kind === 0) return null;
  if (kind === 1) return random() < 0.5;
  if (kind === 2) return random() * 200 - 100;
  if (kind === 3) return text(random, `${SAFE} \n\t`, 20);
  if (kind === 4 || kind === 5) {
    return Array.from({ length: integer(random, 0, 4) }, () => jsonValue(random, depth + 1));
  }
  const entries = Array.from({ length: integer(random, 0, 4) }, () => [
    text(random, "abc", 6),
    jsonValue(random, depth + 1),
  ]);
  return Object.fromEntries(entries);
}

function nearValidQuestions(random) {
  const count = integer(random, 1, 4);
  return Array.from({ length: count }, () => {
    const type = pick(random, ["choice", "score", "noul", "bogus"]);
    const options = Array.from(
      { length: integer(random, 0, type === "choice" ? 6 : 11) },
      () => text(random, SAFE, 8),
    );
    const question = { type, instructions: text(random, "abc ", 20) };
    if (random() < 0.8) question.options = options;
    if (random() < 0.2) question.id = text(random, SAFE, 6);
    if (random() < 0.2) question.criteria = jsonValue(random);
    return question;
  });
}

function checkQuestions(questions) {
  if (!Array.isArray(questions) || questions.length === 0) {
    throw new Error("normalizeQuestions returned an empty or non-array value");
  }
  for (const question of questions) {
    if (!QUESTION_TYPES.has(question.type)) throw new Error(`unexpected type ${question.type}`);
    if (typeof question.instructions !== "string" || question.instructions.trim() === "") {
      throw new Error("empty instructions survived normalization");
    }
    if (question.instructions.trim() !== question.instructions) {
      throw new Error("instructions were not trimmed");
    }
    if (!Array.isArray(question.options)) throw new Error("options is not an array");
    if (question.type === "choice" && (question.options.length < 2 || question.options.length > 255)) {
      throw new Error(`choice option count ${question.options.length}`);
    }
    if (question.type === "score" && (question.options.length < 2 || question.options.length > 10)) {
      throw new Error(`score option count ${question.options.length}`);
    }
    if (question.type === "noul" && question.options.length !== 2) {
      throw new Error(`noul option count ${question.options.length}`);
    }
  }
}

function expectedLength(state, questions, maxStateTokens) {
  let total = 2 + Math.min(state.length, maxStateTokens) + 1;
  for (const question of questions) {
    total += 1 + question.instructionIds.length;
    for (const option of question.optionIds) total += 1 + option.length;
  }
  return total;
}

function checkDecisionInput(input, state, questions, maxStateTokens, maxLen) {
  if (input.seg.length !== input.inputIds.length) throw new Error("seg length mismatch");
  if (input.pairQ.length !== input.totalPairs) throw new Error("pair_q length mismatch");
  if (input.pairOpt.length !== input.totalPairs) throw new Error("pair_opt length mismatch");
  if (input.length !== input.inputIds.length) throw new Error("length mismatch");
  if (input.length > maxLen) throw new Error("length exceeds maxLen");
  const slots = input.groups.flat();
  if (slots.some((slot, index) => slot !== index)) throw new Error("group slots are not consecutive");
  if (input.truncated !== (state.length > maxStateTokens)) throw new Error("truncation flag mismatch");
  if (expectedLength(state, questions, maxStateTokens) !== input.length) {
    throw new Error("layout length disagrees with the input");
  }
}

export const TARGETS = [
  {
    name: "normalize-questions",
    generate(random) {
      return random() < 0.5 ? jsonValue(random) : nearValidQuestions(random);
    },
    check(input) {
      let normalized;
      try {
        normalized = normalizeQuestions(input);
      } catch (error) {
        if (error instanceof TypeError) return;
        throw error;
      }
      checkQuestions(normalized);
    },
  },
  {
    name: "softmax",
    generate(random) {
      const logits = Array.from({ length: integer(random, 0, 24) }, () => random() * 200 - 100);
      return { logits, temperature: random() * 5 + 0.01 };
    },
    check({ logits, temperature }) {
      if (logits.length === 0) {
        try {
          softmaxWithTemperature(logits, temperature);
        } catch (error) {
          if (error instanceof TypeError) return;
          throw error;
        }
        throw new Error("empty logits did not throw");
      }
      const probabilities = softmaxWithTemperature(logits, temperature);
      if (probabilities.length !== logits.length) throw new Error("probability length mismatch");
      const sum = probabilities.reduce((carry, value) => carry + value, 0);
      if (!Number.isFinite(sum) || Math.abs(sum - 1) > 1e-9) throw new Error(`sum ${sum}`);
      if (probabilities.some((value) => !Number.isFinite(value) || value < 0 || value > 1)) {
        throw new Error("probability outside [0, 1]");
      }
    },
  },
  {
    name: "decision-input",
    generate(random) {
      const state = Array.from({ length: integer(random, 0, 30) }, () => integer(random, 0, 999));
      const questions = Array.from({ length: integer(random, 1, 3) }, () => ({
        instructionIds: Array.from({ length: integer(random, 0, 4) }, () => integer(random, 0, 999)),
        optionIds: Array.from({ length: integer(random, 2, 4) }, () =>
          Array.from({ length: integer(random, 0, 4) }, () => integer(random, 0, 999)),
        ),
      }));
      return {
        state,
        questions,
        maxStateTokens: integer(random, 1, 30),
        maxLen: integer(random, 5, 200),
      };
    },
    check({ state, questions, maxStateTokens, maxLen }) {
      try {
        const input = buildDecisionInput({
          stateIds: state,
          markers: MARKERS,
          questions,
          maxStateTokens,
          maxLen,
        });
        checkDecisionInput(input, state, questions, maxStateTokens, maxLen);
      } catch (error) {
        if (!(error instanceof DecisionInputTooLongError)) throw error;
        if (expectedLength(state, questions, maxStateTokens) <= maxLen) {
          throw new Error("threw DecisionInputTooLongError under the limit", { cause: error });
        }
      }
    },
  },
  {
    name: "hf-url",
    generate(random) {
      return {
        model: `${nonEmptyText(random, "abcdefghijklmnopqrstuvwxyz-")}/${nonEmptyText(random, "abcdefghijklmnopqrstuvwxyz.-")}`,
        revision: random() < 0.5 ? "" : text(random, "abcdef0123456789", 40),
        parts: Array.from({ length: integer(random, 0, 4) }, () =>
          random() < 0.3 ? "" : text(random, SAFE, 10),
        ),
      };
    },
    check({ model, revision, parts }) {
      const url = hfUrl(model, revision, ...parts);
      if (!url.startsWith(`https://huggingface.co/${model}/resolve/`)) {
        throw new Error(`unexpected origin or path: ${url}`);
      }
      if (url.slice("https://".length).includes("//")) throw new Error("empty path segment");
      if (!url.endsWith(parts.filter(Boolean).join("/"))) throw new Error("path parts were dropped");
      const parsed = new URL(url);
      if (parsed.origin !== "https://huggingface.co") throw new Error("origin changed");
    },
  },
];

function signatureOf(name, error) {
  const message = String(error?.message ?? error).split("\n")[0].slice(0, 120);
  return `${name}: ${error?.name ?? "Error"}: ${message}`;
}

function knownFindings(root) {
  const path = join(root, "fuzz", "known-findings.json");
  if (!existsSync(path)) return {};
  return JSON.parse(readFileSync(path, "utf8").replace(/^\uFEFF/, ""));
}

function main() {
  const root = process.cwd();
  const smoke = process.argv.includes("--smoke");
  const casesFlag = process.argv.indexOf("--cases");
  const cases = smoke ? 400 : casesFlag === -1 ? 2000 : Number(process.argv[casesFlag + 1]);
  const seedFlag = process.argv.indexOf("--seed");
  const seed = seedFlag === -1 ? 20261201 : Number(process.argv[seedFlag + 1]);
  if (!Number.isFinite(cases) || cases < 1) {
    console.error("error: --cases must be a positive number");
    process.exit(1);
  }
  if (!Number.isFinite(seed)) {
    console.error("error: --seed must be a number");
    process.exit(1);
  }

  const known = knownFindings(root);
  const failures = [];
  const reportDir = join(root, "reports", "fuzz");

  for (const target of TARGETS) {
    const random = prng(seed ^ [...target.name].reduce((hash, char) => hash + char.charCodeAt(0), 0));
    let finding = null;
    for (let index = 0; index < cases && finding === null; index += 1) {
      const input = target.generate(random);
      try {
        target.check(input);
      } catch (error) {
        finding = { input, error };
      }
    }
    if (finding === null) {
      console.log(`fuzz: ${target.name} ok (${cases} cases)`);
      continue;
    }
    const signature = signatureOf(target.name, finding.error);
    if (known[signature] !== undefined) {
      console.log(`fuzz: ${target.name} known (${signature})`);
      continue;
    }
    failures.push(signature);
    mkdirSync(reportDir, { recursive: true });
    const file = join(reportDir, `${target.name.replaceAll(/[^a-z0-9-]+/gi, "-")}.json`);
    writeFileSync(
      file,
      JSON.stringify({ signature, seed, input: finding.input, error: String(finding.error) }, null, 2),
    );
    console.error(`error: new finding in ${target.name}: ${signature}`);
  }

  if (failures.length > 0) return 1;
  console.log(`fuzz: ${TARGETS.length} targets clean (seed ${seed})`);
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
