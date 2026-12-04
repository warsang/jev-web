import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";

import {
  evaluateOntology,
  failures,
  parseOntology,
  scanCoverage,
} from "./check-ontology.mjs";

function fixture(files) {
  const root = mkdtempSync(join(tmpdir(), "ontology-"));
  for (const [name, content] of Object.entries(files)) {
    const full = join(root, name);
    mkdirSync(join(full, ".."), { recursive: true });
    writeFileSync(full, content);
  }
  return root;
}

const spec = (surfaces) => JSON.stringify({ surfaces });

test("parseOntology validates every surface", () => {
  const surfaces = parseOntology(
    spec({
      families: { rule: "INV-01", entries: ["a", "b", "a"], coveredBy: ["src/x.mjs"] },
    }),
  );
  assert.deepEqual(surfaces[0].entries, ["a", "b"]);
  assert.equal(surfaces[0].rule, "INV-01");

  assert.throws(() => parseOntology("{}"), /surfaces object/);
  assert.throws(() => parseOntology(spec({ x: { entries: ["a"] } })), /rule must name/);
  assert.throws(() => parseOntology(spec({ x: { rule: "r", entries: [] } })), /non-empty array/);
  assert.throws(() => parseOntology(spec({ x: { rule: "r", entries: [" "] } })), /non-empty string/);
  assert.throws(
    () => parseOntology(spec({ x: { rule: "r", entries: ["a"], coveredBy: [1] } })),
    /coveredBy entries must be strings/,
  );
});

test("coverage is measured against the declared files", () => {
  const root = fixture({
    "src/registry.mjs": 'register("laya");\nregister("bekko");\n',
    "src/other.mjs": 'register("vega");\n',
  });
  try {
    const surface = {
      name: "families",
      rule: "INV-01",
      entries: ["laya", "bekko", "vega", "clef"],
      coveredBy: ["src/registry.mjs"],
    };
    const coverage = scanCoverage(surface, root);
    assert.deepEqual(coverage.covered, ["laya", "bekko"]);
    assert.deepEqual(coverage.missing, ["vega", "clef"]);
    assert.equal(coverage.total, 4);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("a surface covered by nothing is zero, not full", () => {
  const root = fixture({ "src/registry.mjs": "nothing\n" });
  try {
    const surface = { name: "s", rule: "r", entries: ["a"], coveredBy: [] };
    assert.deepEqual(scanCoverage(surface, root), { covered: [], missing: ["a"], total: 1 });
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("share and count floors both fail independently", () => {
  const root = fixture({ "src/registry.mjs": 'register("a");\n' });
  try {
    const surfaces = [
      { name: "full", rule: "r", entries: ["a"], coveredBy: ["src/registry.mjs"] },
      { name: "thin", rule: "r", entries: ["a", "b", "c"], coveredBy: ["src/registry.mjs"] },
    ];
    const results = evaluateOntology(surfaces, root, {
      full: { share: 100, covered: 1 },
      thin: { share: 90, covered: 3 },
    });
    const problems = failures(results);
    assert.equal(problems.length, 2);
    assert.match(problems[0], /thin: 1\/3 \(33\.3%\) is below the share floor 90%/);
    assert.match(problems[1], /thin: 1 covered is below the count floor 3/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("a surface without a recorded floor is a failure, so a new surface must be classified", () => {
  const root = fixture({ "src/registry.mjs": "a\n" });
  try {
    const surfaces = [{ name: "new", rule: "r", entries: ["a"], coveredBy: ["src/registry.mjs"] }];
    const problems = failures(evaluateOntology(surfaces, root, {}));
    assert.equal(problems.length, 1);
    assert.match(problems[0], /no floor recorded/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("a capability present in the code but absent from the spec fails", () => {
  const root = fixture({
    "src/registry.mjs": 'registerDecisionFamily("open-jev", {});\nregisterDecisionFamily("ghost", {});\n',
  });
  try {
    const surfaces = [
      {
        name: "families",
        rule: "INV-03",
        entries: ["open-jev"],
        coveredBy: ["src/registry.mjs"],
        discover: { paths: ["src/registry.mjs"], pattern: 'registerDecisionFamily\\("([^"]+)"' },
      },
    ];
    const results = evaluateOntology(surfaces, root, { families: { share: 100, covered: 1 } });
    assert.deepEqual(results[0].undeclared, ["ghost"]);
    assert.match(failures(results).join("\n"), /"ghost" exists in the code but is not declared/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("discovery ignores matches that only appear in comments", () => {
  const root = fixture({
    "src/registry.mjs": 'registerDecisionFamily("real", {});\n',
    "src/example.mjs": '/* registerDecisionFamily("documented-only", {}) */\n// registerDecisionFamily("line-comment", {})\n',
  });
  try {
    const surfaces = [
      {
        name: "families",
        rule: "INV-03",
        entries: ["real"],
        coveredBy: ["src/registry.mjs"],
        discover: { paths: ["src/registry.mjs", "src/example.mjs"], pattern: 'registerDecisionFamily\\("([^"]+)"' },
      },
    ];
    const results = evaluateOntology(surfaces, root, { families: { share: 100, covered: 1 } });
    assert.deepEqual(results[0].undeclared, []);
    assert.deepEqual(failures(results), []);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("a surface without a discover block has no undeclared entries", () => {
  const root = fixture({ "src/registry.mjs": 'registerDecisionFamily("anything", {})\n' });
  try {
    const surfaces = [{ name: "s", rule: "r", entries: ["a"], coveredBy: ["src/registry.mjs"] }];
    const results = evaluateOntology(surfaces, root, { s: { share: 0, covered: 0 } });
    assert.deepEqual(results[0].undeclared, []);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
