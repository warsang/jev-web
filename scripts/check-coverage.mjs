import { existsSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

export const MINIMUM_COVERAGE = 80;
export const METRICS = ["lines", "branches", "functions", "statements"];

export function parseBaseline(text) {
  const payload = JSON.parse(text.replace(/^\uFEFF/, ""));
  if (payload === null || typeof payload !== "object" || Array.isArray(payload)) {
    throw new TypeError("coverage baseline must be a JSON object");
  }
  const floors = {};
  for (const metric of METRICS) {
    const value = Number(payload[metric]);
    if (!Number.isFinite(value)) {
      throw new TypeError(`${metric}: floor must be a finite number`);
    }
    floors[metric] = value;
  }
  return floors;
}

export function evaluateCoverage(total, floors, { minimum = MINIMUM_COVERAGE } = {}) {
  const failures = [];
  for (const metric of METRICS) {
    const floor = Math.max(floors[metric], minimum);
    const measured = total?.[metric]?.pct;
    const actual = Number(measured);
    if (!Number.isFinite(actual)) {
      failures.push(`${metric}: no measured percentage`);
      continue;
    }
    if (actual < floor) {
      failures.push(
        `${metric}: ${actual.toFixed(2)}% is below the ${floor}% floor; add a test for the ` +
          "behaviour you changed, or re-baseline deliberately in the same commit.",
      );
    }
  }
  return failures;
}

export function formatTable(total, floors) {
  const lines = [`${"metric".padEnd(12)}  actual  floor`];
  for (const metric of METRICS) {
    const floor = Math.max(floors[metric], MINIMUM_COVERAGE);
    const actual = Number(total?.[metric]?.pct);
    lines.push(
      `${metric.padEnd(12)}  ${actual.toFixed(2).padStart(6)}%  ${String(floor).padStart(4)}%  ${
        actual >= floor ? "ok" : "DROP"
      }`,
    );
  }
  return lines.join("\n");
}

function main() {
  const root = process.cwd();
  const baselinePath = join(root, "infra", "ci", "coverage-baseline.json");
  const summaryPath = join(root, "reports", "coverage", "coverage-summary.json");
  if (!existsSync(baselinePath)) {
    console.error(`error: missing baseline: ${relative(root, baselinePath)}`);
    return 1;
  }
  if (!existsSync(summaryPath)) {
    console.error(`error: missing coverage summary: ${relative(root, summaryPath)}; run npm run coverage`);
    return 1;
  }
  let floors;
  try {
    floors = parseBaseline(readFileSync(baselinePath, "utf8"));
  } catch (error) {
    console.error(`error: cannot parse ${relative(root, baselinePath)}: ${error.message}`);
    return 1;
  }
  const summary = JSON.parse(readFileSync(summaryPath, "utf8").replace(/^\uFEFF/, ""));
  const total = summary.total;
  if (total === undefined) {
    console.error("error: the coverage summary has no total");
    return 1;
  }
  console.log(formatTable(total, floors));
  const failures = evaluateCoverage(total, floors);
  if (failures.length > 0) {
    for (const failure of failures) console.error(`error: ${failure}`);
    return 1;
  }
  console.log(`coverage floors hold (minimum ${MINIMUM_COVERAGE}%)`);
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
