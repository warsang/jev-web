import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

import { TARGETS } from "../../fuzz/run.mjs";

function readJson(path) {
  return JSON.parse(readFileSync(path, "utf8").replace(/^\uFEFF/, ""));
}

function testFileCount(root) {
  const count = (directory) =>
    existsSync(directory)
      ? readdirSync(directory).filter((name) => name.endsWith(".test.mjs")).length
      : 0;
  return count(join(root, "test")) + count(join(root, "spec", "properties"));
}

function commitOf(root) {
  const result = spawnSync("git", ["rev-parse", "--short", "HEAD"], { cwd: root, encoding: "utf8" });
  if (result.status !== 0) return "unknown";
  return String(result.stdout).trim();
}

function desloppifyScores(root) {
  const recorded = join(root, "infra", "ci", "code-health.json");
  if (existsSync(recorded)) {
    const payload = readJson(recorded);
    return Object.fromEntries(
      Object.entries(payload).filter(([, value]) => Number.isFinite(Number(value))),
    );
  }
  const scores = {};
  for (const language of ["javascript", "typescript", "python"]) {
    const path = join(root, ".desloppify", `state-${language}.json`);
    if (!existsSync(path)) continue;
    const state = readJson(path);
    if (Number.isFinite(Number(state.objective_score))) {
      scores[language] = Number(state.objective_score);
    }
  }
  return scores;
}

export function collect(root = process.cwd()) {
  const summaryPath = join(root, "reports", "coverage", "coverage-summary.json");
  const coverage = existsSync(summaryPath) ? readJson(summaryPath).total : null;
  const properties = readJson(join(root, "spec", "properties.json")).properties.length;
  const monitors = readJson(join(root, "spec", "runtime-monitors.json")).monitors.length;
  return {
    measuredAt: new Date().toISOString().slice(0, 10),
    commit: commitOf(root),
    coverage,
    inventory: {
      properties,
      monitors,
      fuzzTargets: TARGETS.length,
      testFiles: testFileCount(root),
    },
    codeHealth: desloppifyScores(root),
    invariants: readJson(join(root, "spec", "invariants.json")).rules ?? {},
    ontology: readJson(join(root, "spec", "ontology.json")).surfaces ?? {},
  };
}

export function writeSnapshot(snapshot, root = process.cwd()) {
  const directory = join(root, "reports", "assurance");
  mkdirSync(directory, { recursive: true });
  const path = join(directory, "snapshot.json");
  writeFileSync(path, `${JSON.stringify(snapshot, null, 2)}\n`);
  return path;
}

function main() {
  const path = writeSnapshot(collect());
  console.log(`assurance: wrote ${path}`);
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
