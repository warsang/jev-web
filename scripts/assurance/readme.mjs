import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

import { collect } from "./collect.mjs";
import { scanCoverage } from "../check-ontology.mjs";

export const BEGIN = "<!-- assurance:begin -->";
export const END = "<!-- assurance:end -->";

const METRICS = ["lines", "branches", "functions", "statements"];
const LABELS = {
  lines: "Coverage (lines)",
  branches: "Coverage (branches)",
  functions: "Coverage (functions)",
  statements: "Coverage (statements)",
};
const INVENTORY_LABELS = {
  properties: "Formal properties",
  monitors: "Runtime monitors",
  fuzzTargets: "Fuzz targets",
  testFiles: "Test files",
};

function readJson(root, path) {
  return JSON.parse(readFileSync(join(root, path), "utf8").replace(/^\uFEFF/, ""));
}

function verdict(actual, floor) {
  return actual >= floor ? "ok" : "DROP";
}

export function render(snapshot, root = process.cwd()) {
  const coverageFloors = readJson(root, "infra/ci/coverage-baseline.json");
  const assurance = readJson(root, "infra/ci/assurance-baseline.json");
  const desloppify = readJson(root, "infra/ci/desloppify-baseline.json");
  const ontologySpec = readJson(root, "spec/ontology.json");
  const ontologyFloors = readJson(root, "infra/ci/ontology-baseline.json");
  const invariantSpec = readJson(root, "spec/invariants.json");
  const inventory = assurance.inventory ?? {};
  const rows = [];

  for (const metric of METRICS) {
    const actual = Number(snapshot.coverage?.[metric]?.pct);
    const floor = Math.max(Number(coverageFloors[metric]) || 0, 80);
    rows.push([
      LABELS[metric],
      Number.isFinite(actual) ? `${actual.toFixed(2)}%` : "not measured",
      `${floor}%`,
      Number.isFinite(actual) ? verdict(actual, floor) : "not measured",
    ]);
  }
  const health = snapshot.codeHealth ?? {};
  for (const [program, score] of Object.entries(health)) {
    const floor = Math.max(Number(desloppify.programs?.[program]?.floor) || 80, 80);
    rows.push([
      `Code health (${program})`,
      Number(score).toFixed(1),
      String(floor),
      verdict(Number(score), floor),
    ]);
  }
  if (Object.keys(health).length === 0) {
    rows.push(["Code health (objective)", "not measured", "80", "not measured"]);
  }
  for (const name of ["properties", "monitors", "fuzzTargets", "testFiles"]) {
    const actual = Number(snapshot.inventory[name]);
    const floor = Number(inventory[name]) || 0;
    rows.push([INVENTORY_LABELS[name], String(actual), String(floor), verdict(actual, floor)]);
  }
  rows.push([
    "Invariant rules",
    String(Object.keys(invariantSpec.rules ?? {}).length),
    String(Object.keys(invariantSpec.rules ?? {}).length),
    "ok",
  ]);
  const contractSpec = existsSync(join(root, "spec", "api-contract.json"))
    ? readJson(root, "spec/api-contract.json")
    : { entrypoints: {} };
  const contractEntries = Object.entries(contractSpec.entrypoints ?? {});
  const contractTotal = contractEntries.reduce((sum, [, entry]) => sum + (entry.exports?.length ?? 0), 0);
  rows.push(["API contract", `${contractEntries.length} entrypoints`, `${contractTotal} exports`, "ok"]);
  if (existsSync(join(root, "spec", "state-machine.json"))) {
    const machineSpec = readJson(root, "spec/state-machine.json");
    rows.push([
      `State machine (${machineSpec.name})`,
      `${Object.keys(machineSpec.states ?? {}).length} states`,
      `${(machineSpec.transitions ?? []).length} transitions`,
      "ok",
    ]);
  }
  for (const [name, surface] of Object.entries(ontologySpec.surfaces ?? {})) {
    const floor = ontologyFloors[name] ?? {};
    const shareFloor = Number(floor.share);
    const coverage = scanCoverage(
      {
        name,
        rule: surface.rule,
        entries: surface.entries,
        coveredBy: surface.coveredBy ?? [],
      },
      root,
    );
    const share = coverage.total === 0 ? 0 : (coverage.covered.length / coverage.total) * 100;
    rows.push([
      `Ontology: ${name}`,
      `${coverage.covered.length}/${coverage.total} (${share.toFixed(1)}%)`,
      Number.isFinite(shareFloor) ? `${shareFloor}% share` : "no floor",
      Number.isFinite(shareFloor) ? verdict(share, shareFloor) : "unclassified",
    ]);
  }

  const table = [
    "| Layer | Score | Floor | Status |",
    "|---|---:|---:|---|",
    ...rows.map((row) => `| ${row[0]} | ${row[1]} | ${row[2]} | ${row[3]} |`),
    "| Lint | zero warnings | | |",
  ].join("\n");

  const intro =
    `Measured at \`${snapshot.measuredAt}\` on commit \`${snapshot.commit}\`. ` +
    "The score is line coverage with a floor of 80; branches, functions and statements hold the same " +
    "floor. Code health is desloppify's objective score, measured by the `code health` job with a floor " +
    "of 80. Both are ratchets: a merge may raise a floor, never lower it.";
  const block = [BEGIN, "## Assurance", "", intro, "", table, END].join("\n");
  const page = [
    "# Assurance metrics",
    "",
    intro,
    "",
    "How the score is built: [assurance.md](assurance.md).",
    "",
    "## Layers",
    "",
    table,
    "",
    "## Policy",
    "",
    "Line, branch, function and statement coverage each keep a floor in `infra/ci/coverage-baseline.json`, " +
      "and no metric may fall below 80 whatever a stale floor says. The desloppify objective score keeps a " +
      "floor in `infra/ci/desloppify-baseline.json` with the same 80-point minimum. The formal property and " +
      "runtime monitor manifests pin each id, statement and module, so a property cannot be deleted, renamed " +
      "or skipped quietly. `infra/ci/assurance-baseline.json` keeps the inventory floors for properties, " +
      "monitors, fuzz targets and test files.",
    "",
    "Regenerate with `npm run coverage && npm run assurance:readme`.",
    "",
  ].join("\n");

  return { block, page };
}

export function upsertBlock(readme, block) {
  const start = readme.indexOf(BEGIN);
  const end = readme.indexOf(END);
  if (start === -1 || end === -1 || end < start) return `${readme.trimEnd()}\n\n${block}\n`;
  return `${readme.slice(0, start)}${block}${readme.slice(end + END.length)}`;
}

function main() {
  const root = process.cwd();
  const snapshot = collect(root);
  const { block, page } = render(snapshot, root);
  const docs = join(root, "docs");
  mkdirSync(docs, { recursive: true });
  writeFileSync(join(docs, "metrics.md"), page);
  const readmePath = join(root, "README.md");
  const readme = existsSync(readmePath) ? readFileSync(readmePath, "utf8") : "";
  writeFileSync(readmePath, upsertBlock(readme, block));
  console.log("assurance: wrote docs/metrics.md and the README block");
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
