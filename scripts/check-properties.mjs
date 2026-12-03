import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

const ID = /^[A-Z]{1,4}-\d{2}$/;
const TITLE = /^\[([A-Z]{1,4}-\d{2})\] (.+)$/;
const TEST_CALL = /(?:^|\n)\s*test\s*\(\s*(?:"([^"]*)"|'([^']*)'|`([^`]*)`)/g;
const BANNED = /\b(?:test|it|describe)\.(?:skip|todo|only)\s*\(/;

export function parseManifest(text) {
  const payload = JSON.parse(text.replace(/^\uFEFF/, ""));
  const entries = payload?.properties;
  if (!Array.isArray(entries) || entries.length === 0) {
    throw new TypeError("spec/properties.json needs a non-empty properties array");
  }
  const seen = new Set();
  return entries.map((entry, index) => {
    if (entry === null || typeof entry !== "object" || Array.isArray(entry)) {
      throw new TypeError(`properties[${index}] must be an object`);
    }
    if (typeof entry.id !== "string" || !ID.test(entry.id)) {
      throw new TypeError(`properties[${index}].id must look like P-01`);
    }
    if (seen.has(entry.id)) throw new TypeError(`duplicate property id ${entry.id}`);
    seen.add(entry.id);
    if (typeof entry.statement !== "string" || entry.statement.trim() === "") {
      throw new TypeError(`${entry.id}: statement must be a non-empty string`);
    }
    if (typeof entry.module !== "string" || !entry.module.endsWith(".mjs")) {
      throw new TypeError(`${entry.id}: module must be an .mjs path`);
    }
    if (typeof entry.test !== "string" || !entry.test.endsWith(".property.test.mjs")) {
      throw new TypeError(`${entry.id}: test must be a .property.test.mjs path`);
    }
    return {
      id: entry.id,
      statement: entry.statement,
      module: entry.module.replaceAll("\\", "/"),
      test: entry.test.replaceAll("\\", "/"),
    };
  });
}

export function extractTests(source) {
  const titles = [];
  for (const match of source.matchAll(TEST_CALL)) {
    titles.push(match[1] ?? match[2] ?? match[3]);
  }
  return { titles, banned: BANNED.test(source) };
}

export function propertyFiles(root) {
  const directory = join(root, "spec", "properties");
  if (!existsSync(directory)) return [];
  return readdirSync(directory)
    .filter((name) => name.endsWith(".property.test.mjs"))
    .map((name) => `spec/properties/${name}`);
}

export function evaluateManifest(properties, root) {
  const failures = [];
  const byId = new Map();
  for (const property of properties) {
    if (byId.has(property.id)) failures.push(`${property.id} is declared twice in spec/properties.json`);
    byId.set(property.id, property);
    if (!existsSync(join(root, property.module))) {
      failures.push(`${property.id}: module ${property.module} does not exist`);
    }
    if (!existsSync(join(root, property.test))) {
      failures.push(`${property.id}: test ${property.test} does not exist`);
    }
  }

  const registered = new Set(properties.map((property) => property.test));
  const files = propertyFiles(root);
  for (const file of files) {
    if (!registered.has(file)) failures.push(`${file} is not registered in spec/properties.json`);
  }
  for (const file of registered) {
    if (!files.includes(file)) failures.push(`${file} is registered but missing on disk`);
  }

  const found = new Map();
  for (const file of files) {
    const source = readFileSync(join(root, file), "utf8");
    const { titles, banned } = extractTests(source);
    if (banned) failures.push(`${file}: property tests may not be skipped, todo or only`);
    for (const title of titles) {
      const match = TITLE.exec(title);
      if (!match) {
        failures.push(`${file}: test "${title}" must be named "[ID] statement"`);
        continue;
      }
      const [, id, statement] = match;
      const property = byId.get(id);
      if (property === undefined) {
        failures.push(`${file}: ${id} is not registered in spec/properties.json`);
        continue;
      }
      if (found.has(id)) {
        failures.push(`${id} has more than one test (${found.get(id)} and ${file})`);
        continue;
      }
      found.set(id, file);
      if (property.test !== file) {
        failures.push(`${id}: manifest test is ${property.test}, but the test lives in ${file}`);
      }
      if (property.statement !== statement) {
        failures.push(`${id}: statement drifted from the manifest`);
      }
    }
  }

  for (const property of properties) {
    if (!found.has(property.id)) failures.push(`${property.id}: no matching property test`);
  }
  return failures;
}

function main() {
  const root = process.cwd();
  const manifestPath = join(root, "spec", "properties.json");
  if (!existsSync(manifestPath)) {
    console.error("error: spec/properties.json is missing");
    return 1;
  }
  let properties;
  try {
    properties = parseManifest(readFileSync(manifestPath, "utf8"));
  } catch (error) {
    console.error(`error: cannot parse spec/properties.json: ${error.message}`);
    return 1;
  }
  const failures = evaluateManifest(properties, root);
  if (failures.length > 0) {
    for (const failure of failures) console.error(`error: ${failure}`);
    return 1;
  }
  console.log(`formal property manifest holds (${properties.length} properties, ${propertyFiles(root).length} files)`);
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
