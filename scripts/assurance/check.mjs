import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

import { evaluateCoverage, formatTable, parseBaseline } from "../check-coverage.mjs";
import { collect } from "./collect.mjs";

export function evaluateInventory(inventory, floors) {
  const failures = [];
  for (const [name, floor] of Object.entries(floors)) {
    const actual = Number(inventory[name]);
    if (!Number.isFinite(actual)) {
      failures.push(`${name}: no measured count`);
      continue;
    }
    if (actual < floor) {
      failures.push(`${name}: ${actual} is below the floor ${floor}`);
    }
  }
  return failures;
}

function main() {
  const root = process.cwd();
  const coveragePath = join(root, "infra", "ci", "coverage-baseline.json");
  const assurancePath = join(root, "infra", "ci", "assurance-baseline.json");
  if (!existsSync(coveragePath) || !existsSync(assurancePath)) {
    console.error("error: a baseline is missing under infra/ci");
    return 1;
  }
  const floors = parseBaseline(readFileSync(coveragePath, "utf8"));
  const assurance = JSON.parse(readFileSync(assurancePath, "utf8").replace(/^\uFEFF/, ""));
  const snapshot = collect(root);
  const failures = [];

  if (snapshot.coverage === null) {
    failures.push("coverage: no summary; run npm run coverage first");
  } else {
    console.log(formatTable(snapshot.coverage, floors));
    failures.push(...evaluateCoverage(snapshot.coverage, floors));
  }

  failures.push(...evaluateInventory(snapshot.inventory, assurance.inventory ?? {}));
  for (const [name, value] of Object.entries(snapshot.inventory)) {
    console.log(`${name.padEnd(12)}  ${String(value).padStart(4)}  floor ${String(assurance.inventory?.[name] ?? 0)}`);
  }
  if (snapshot.codeHealth !== null) {
    for (const [program, score] of Object.entries(snapshot.codeHealth ?? {})) {
      console.log(
        `${program.padEnd(20)}  ${Number(score).toFixed(1).padStart(4)}  (desloppify objective, see code health job)`,
      );
    }
  }

  if (failures.length > 0) {
    for (const failure of failures) console.error(`error: ${failure}`);
    return 1;
  }
  console.log("assurance: every floor holds");
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
