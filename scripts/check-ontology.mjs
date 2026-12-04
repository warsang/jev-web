import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

import { listFiles } from "./check-invariants.mjs";

export function parseOntology(text) {
  const payload = JSON.parse(text.replace(/^\uFEFF/, ""));
  const surfaces = payload?.surfaces;
  if (surfaces === null || typeof surfaces !== "object" || Array.isArray(surfaces)) {
    throw new TypeError("spec/ontology.json needs a surfaces object");
  }
  return Object.entries(surfaces).map(([name, surface]) => {
    if (surface === null || typeof surface !== "object" || Array.isArray(surface)) {
      throw new TypeError(`${name}: surface must be an object`);
    }
    if (typeof surface.rule !== "string" || surface.rule.trim() === "") {
      throw new TypeError(`${name}: rule must name the invariant that covers it`);
    }
    if (!Array.isArray(surface.entries) || surface.entries.length === 0) {
      throw new TypeError(`${name}: entries must be a non-empty array`);
    }
    for (const entry of surface.entries) {
      if (typeof entry !== "string" || entry.trim() === "") {
        throw new TypeError(`${name}: every entry must be a non-empty string`);
      }
    }
    const coveredBy = surface.coveredBy ?? [];
    if (!Array.isArray(coveredBy)) throw new TypeError(`${name}: coveredBy must be an array`);
    for (const pattern of coveredBy) {
      if (typeof pattern !== "string") throw new TypeError(`${name}: coveredBy entries must be strings`);
    }
    const discover = surface.discover ?? null;
    if (discover !== null) {
      if (typeof discover !== "object" || Array.isArray(discover)) {
        throw new TypeError(`${name}: discover must be an object`);
      }
      if (!Array.isArray(discover.paths) || discover.paths.length === 0) {
        throw new TypeError(`${name}: discover.paths must be a non-empty array`);
      }
      if (typeof discover.pattern !== "string" || discover.pattern.length === 0) {
        throw new TypeError(`${name}: discover.pattern must be a non-empty string`);
      }
      try {
        new RegExp(discover.pattern);
      } catch (error) {
        throw new TypeError(`${name}: discover.pattern does not compile`, { cause: error });
      }
    }
    return {
      name,
      rule: surface.rule,
      entries: [...new Set(surface.entries)],
      coveredBy,
      discover,
    };
  });
}

function withoutComments(text) {
  return text
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/^\s*\/\/.*$/gm, "");
}

export function discoverEntries(surface, root) {
  if (surface.discover === null || surface.discover === undefined) return [];
  const regex = new RegExp(surface.discover.pattern, "g");
  const files = listFiles(root, surface.discover.paths);
  const found = new Map();
  for (const file of files) {
    const text = withoutComments(readFileSync(join(root, file), "utf8"));
    for (const match of text.matchAll(regex)) {
      const id = match[1];
      if (id === undefined) continue;
      found.set(id, file);
    }
  }
  return [...found.keys()];
}

export function undeclaredEntries(surface, root) {
  const declared = new Set(surface.entries);
  return discoverEntries(surface, root).filter((id) => !declared.has(id));
}

export function scanCoverage(surface, root) {
  const covered = [];
  const missing = [];
  const files = surface.coveredBy.length === 0 ? [] : listFiles(root, surface.coveredBy);
  const corpus = files
    .filter((file) => existsSync(join(root, file)))
    .map((file) => readFileSync(join(root, file), "utf8"))
    .join("\n");
  for (const entry of surface.entries) {
    if (corpus.includes(entry)) covered.push(entry);
    else missing.push(entry);
  }
  return { covered, missing, total: surface.entries.length };
}

export function evaluateOntology(surfaces, root, floors) {
  const results = [];
  for (const surface of surfaces) {
    const coverage = scanCoverage(surface, root);
    const share = coverage.total === 0 ? 0 : (coverage.covered.length / coverage.total) * 100;
    const floor = floors[surface.name] ?? {};
    results.push({
      name: surface.name,
      rule: surface.rule,
      ...coverage,
      share,
      undeclared: undeclaredEntries(surface, root),
      shareFloor: Number.isFinite(Number(floor.share)) ? Number(floor.share) : null,
      countFloor: Number.isFinite(Number(floor.covered)) ? Number(floor.covered) : null,
    });
  }
  return results;
}

export function failures(results) {
  const failed = [];
  for (const result of results) {
    if (result.shareFloor !== null && result.share < result.shareFloor) {
      failed.push(
        `${result.name}: ${result.covered.length}/${result.total} (${result.share.toFixed(1)}%) ` +
          `is below the share floor ${result.shareFloor}%`,
      );
    }
    if (result.countFloor !== null && result.covered.length < result.countFloor) {
      failed.push(
        `${result.name}: ${result.covered.length} covered is below the count floor ${result.countFloor}`,
      );
    }
    if (result.shareFloor === null && result.countFloor === null) {
      failed.push(`${result.name}: no floor recorded in infra/ci/ontology-baseline.json`);
    }
    for (const entry of result.undeclared ?? []) {
      failed.push(
        `${result.name}: "${entry}" exists in the code but is not declared in spec/ontology.json; ` +
          "a new capability must be named there in the same change",
      );
    }
  }
  return failed;
}

function main() {
  const root = process.cwd();
  const specPath = join(root, "spec", "ontology.json");
  const floorPath = join(root, "infra", "ci", "ontology-baseline.json");
  if (!existsSync(specPath)) {
    console.error("error: spec/ontology.json is missing");
    return 1;
  }
  if (!existsSync(floorPath)) {
    console.error("error: infra/ci/ontology-baseline.json is missing");
    return 1;
  }
  const surfaces = parseOntology(readFileSync(specPath, "utf8"));
  const floors = JSON.parse(readFileSync(floorPath, "utf8").replace(/^\uFEFF/, ""));
  const results = evaluateOntology(surfaces, root, floors);
  const pad = Math.max(10, ...results.map((result) => result.name.length));
  console.log(`${"surface".padEnd(pad)}  covered  total  share   rule`);
  for (const result of results) {
    console.log(
      `${result.name.padEnd(pad)}  ${String(result.covered.length).padStart(7)}  ${String(
        result.total,
      ).padStart(5)}  ${`${result.share.toFixed(1)}%`.padStart(5)}  ${result.rule}`,
    );
    for (const entry of result.missing) console.log(`    missing ${entry}`);
  }
  const failed = failures(results);
  if (failed.length > 0) {
    for (const failure of failed) console.error(`error: ${failure}`);
    return 1;
  }
  console.log("ontology floors hold");
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
