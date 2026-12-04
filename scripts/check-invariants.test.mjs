import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";

import { checkRule, listFiles, parseRules } from "./check-invariants.mjs";

function fixture(files) {
  const root = mkdtempSync(join(tmpdir(), "invariants-"));
  for (const [name, content] of Object.entries(files)) {
    const full = join(root, name);
    mkdirSync(join(full, ".."), { recursive: true });
    writeFileSync(full, content);
  }
  return root;
}

const spec = (rules) => JSON.stringify({ rules });

test("parseRules validates ids, kinds, globs and patterns", () => {
  const rules = parseRules(
    spec({
      "INV-01": {
        statement: "s",
        kind: "forbid",
        paths: ["src/**/*.mjs"],
        pattern: "console\\.",
        message: "m",
      },
    }),
  );
  assert.equal(rules[0].id, "INV-01");
  assert.deepEqual(rules[0].allow, []);

  const base = { statement: "s", kind: "forbid", paths: ["src/a.mjs"], pattern: "x", message: "m" };
  assert.throws(() => parseRules(spec({ "nope": base })), /must look like INV-01/);
  assert.throws(() => parseRules(spec({ "INV-01": { ...base, kind: "maybe" } })), /kind must be/);
  assert.throws(() => parseRules(spec({ "INV-01": { ...base, paths: [] } })), /paths must be/);
  assert.throws(() => parseRules(spec({ "INV-01": { ...base, pattern: "(" } })), /does not compile/);
  assert.throws(() => parseRules(spec({ "INV-01": { ...base, statement: " " } })), /statement must be/);
});

test("a forbid rule reports every matching line and honours allow", () => {
  const root = fixture({
    "src/a.mjs": "console.log(1);\nconst x = 2;\nconsole.error(3);\n",
    "src/b.mjs": "export const b = 1;\n",
  });
  try {
    const files = listFiles(root, ["src/**/*.mjs"]);
    assert.deepEqual(files, ["src/a.mjs", "src/b.mjs"]);
    const [rule] = parseRules(
      spec({
        "INV-01": {
          statement: "no console",
          kind: "forbid",
          paths: ["src/**/*.mjs"],
          pattern: "\\bconsole\\.",
          message: "no console",
          allow: ["src/b.mjs"],
        },
      }),
    );
    const violations = checkRule(rule, root, files);
    assert.equal(violations.length, 2);
    assert.deepEqual(violations.map((violation) => violation.line), [1, 3]);
    assert.equal(violations[0].rule, "INV-01");
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("a require rule reports only files that never match", () => {
  const root = fixture({
    "src/a.mjs": "export async function createADecider() {}\n",
    "src/b.mjs": "export const b = 1;\n",
  });
  try {
    const files = listFiles(root, ["src/**/*.mjs"]);
    const [rule] = parseRules(
      spec({
        "INV-01": {
          statement: "factory",
          kind: "require",
          paths: ["src/**/*.mjs"],
          pattern: "export async function create\\w+Decider\\(",
          message: "missing factory",
        },
      }),
    );
    const violations = checkRule(rule, root, files);
    assert.equal(violations.length, 1);
    assert.equal(violations[0].file, "src/b.mjs");
    assert.equal(violations[0].line, 0);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("an empty scope is itself a failure, so a renamed directory cannot hide a rule", () => {
  const root = fixture({ "src/a.mjs": "x\n" });
  try {
    const [rule] = parseRules(
      spec({
        "INV-01": {
          statement: "scoped",
          kind: "forbid",
          paths: ["nowhere/**/*.mjs"],
          pattern: "x",
          message: "m",
        },
      }),
    );
    const violations = checkRule(rule, root, listFiles(root, rule.paths));
    assert.equal(violations.length, 1);
    assert.equal(violations[0].line, 0);
    assert.match(violations[0].message, /no files matched/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("glob matching distinguishes * from **", () => {
  const root = fixture({
    "src/one.mjs": "x\n",
    "src/deep/two.mjs": "x\n",
  });
  try {
    assert.deepEqual(listFiles(root, ["src/*.mjs"]), ["src/one.mjs"]);
    assert.deepEqual(listFiles(root, ["src/**/*.mjs"]), ["src/deep/two.mjs", "src/one.mjs"]);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("a cross-family import is caught whether or not it starts with ./", () => {
  const root = fixture({
    "src/laya/decider.mjs": 'import { createKevDecider } from "../kev/decider.mjs";\n',
    "src/vega/split.mjs": 'import { x } from "./batch.mjs";\n',
  });
  try {
    const [rule] = parseRules(
      spec({
        "INV-02": {
          statement: "families are independent",
          kind: "forbid",
          paths: ["src/**/*.mjs"],
          pattern: "from [\"'][^\"']*(?:laya|strands|bekko|decision2|kev|vega|clef|decision3)/[^\"']*[\"']",
          message: "no cross-family import",
          sameFamilyExempt: true,
        },
      }),
    );
    const violations = checkRule(rule, root, listFiles(root, rule.paths));
    assert.equal(violations.length, 1);
    assert.equal(violations[0].file, "src/laya/decider.mjs");
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
