import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

export function parseContract(text) {
  const payload = JSON.parse(text.replace(/^\uFEFF/, ""));
  const entrypoints = payload?.entrypoints;
  if (entrypoints === null || typeof entrypoints !== "object" || Array.isArray(entrypoints)) {
    throw new TypeError("spec/api-contract.json needs an entrypoints object");
  }
  const parsed = new Map();
  for (const [subpath, entry] of Object.entries(entrypoints)) {
    if (entry === null || typeof entry !== "object" || Array.isArray(entry)) {
      throw new TypeError(`${subpath}: entrypoint must be an object`);
    }
    if (typeof entry.module !== "string" || !entry.module.startsWith("./")) {
      throw new TypeError(`${subpath}: module must be a relative path`);
    }
    if (!Array.isArray(entry.exports) || entry.exports.length === 0) {
      throw new TypeError(`${subpath}: exports must be a non-empty array`);
    }
    const names = new Set();
    for (const name of entry.exports) {
      if (typeof name !== "string" || name.trim() === "") {
        throw new TypeError(`${subpath}: every export must be a non-empty string`);
      }
      if (names.has(name)) throw new TypeError(`${subpath}: duplicate export ${name}`);
      names.add(name);
    }
    parsed.set(subpath, {
      module: entry.module,
      types: typeof entry.types === "string" ? entry.types : null,
      exports: names,
    });
  }
  return parsed;
}

export function declaredSubpaths(pkg) {
  const exports = pkg?.exports;
  if (exports === undefined) return new Set();
  if (typeof exports === "string") return new Set(["."]);
  if (exports === null || typeof exports !== "object" || Array.isArray(exports)) {
    throw new TypeError("package.json exports must be a string, an object or a subpath map");
  }
  const keys = Object.keys(exports);
  const isSubpathMap = keys.some((key) => key === "." || key.startsWith("./"));
  if (!isSubpathMap) return new Set(["."]);
  return new Set(keys.filter((key) => key === "." || key.startsWith("./")).filter((key) => key !== "./package.json"));
}

export function resolveSubpathModule(pkg, subpath) {
  const exports = pkg?.exports;
  if (typeof exports === "string") return exports;
  const entry = exports?.[subpath];
  if (typeof entry === "string") return entry;
  if (entry === null || typeof entry !== "object") return null;
  return entry.import ?? entry.default ?? entry.require ?? null;
}

export function compare(contract, runtime, subpath) {
  const actual = new Set(runtime.filter((name) => name !== "default"));
  const missingInRuntime = [...contract].filter((name) => !actual.has(name)).sort();
  const undocumented = [...actual].filter((name) => !contract.has(name)).sort();
  return { subpath, missingInRuntime, undocumented };
}

async function loadRuntime(root, subpath, pkg) {
  const module = resolveSubpathModule(pkg, subpath);
  if (module === null) throw new Error(`${subpath}: package.json declares no module`);
  const loaded = await import(pathToFileURL(join(root, module)).href);
  return Object.keys(loaded);
}

function readNote(path) {
  try {
    const payload = JSON.parse(readFileSync(path, "utf8"));
    return typeof payload._note === "string" ? payload._note : "";
  } catch {
    return "";
  }
}

async function main() {
  const root = process.cwd();
  const contractPath = join(root, "spec", "api-contract.json");
  const pkg = JSON.parse(readFileSync(join(root, "package.json"), "utf8").replace(/^\uFEFF/, ""));

  if (process.argv.includes("--write")) {
    const declared = [...declaredSubpaths(pkg)].sort();
    const note = existsSync(contractPath)
      ? readNote(contractPath)
      : "The machine-readable API contract for the package entry points.";
    const payload = { _note: note, package: pkg.name ?? null, entrypoints: {} };
    for (const subpath of declared) {
      const module = resolveSubpathModule(pkg, subpath);
      if (module === null) continue;
      const runtime = await loadRuntime(root, subpath, pkg);
      payload.entrypoints[subpath] = {
        module,
        ...(subpath === "." && typeof pkg.types === "string" ? { types: pkg.types } : {}),
        exports: runtime.filter((name) => name !== "default").sort(),
      };
    }
    writeFileSync(contractPath, `${JSON.stringify(payload, null, 2)}\n`);
    console.log(`api contract written for ${declared.length} entrypoint(s)`);
    return 0;
  }

  if (!existsSync(contractPath)) {
    console.error("error: spec/api-contract.json is missing; run with --write");
    return 1;
  }
  let contract;
  try {
    contract = parseContract(readFileSync(contractPath, "utf8"));
  } catch (error) {
    console.error(`error: cannot parse spec/api-contract.json: ${error.message}`);
    return 1;
  }
  const failures = [];
  const declared = declaredSubpaths(pkg);
  for (const subpath of declared) {
    if (!contract.has(subpath)) {
      failures.push(`${subpath}: published in package.json but absent from spec/api-contract.json`);
    }
  }
  for (const subpath of contract.keys()) {
    if (!declared.has(subpath)) {
      failures.push(`${subpath}: in spec/api-contract.json but not published by package.json`);
    }
  }

  let validated = 0;
  for (const [subpath, entry] of contract) {
    if (!declared.has(subpath)) continue;
    if (!existsSync(join(root, entry.module))) {
      failures.push(`${subpath}: contract module ${entry.module} does not exist`);
      continue;
    }
    if (entry.types !== null && !existsSync(join(root, entry.types))) {
      failures.push(`${subpath}: declared types ${entry.types} do not exist`);
    }
    let runtime;
    try {
      runtime = await loadRuntime(root, subpath, pkg);
    } catch (error) {
      failures.push(`${subpath}: cannot import the module (${error.message})`);
      continue;
    }
    const result = compare(entry.exports, runtime, subpath);
    for (const name of result.missingInRuntime) {
      failures.push(`${subpath}: contract lists ${name}, but the module does not export it`);
    }
    for (const name of result.undocumented) {
      failures.push(`${subpath}: the module exports ${name} without a contract entry`);
    }
    validated += 1;
  }

  if (failures.length > 0) {
    for (const failure of failures) console.error(`error: ${failure}`);
    return 1;
  }
  console.log(`api contract holds for ${validated} entrypoint(s)`);
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = await main();
}
