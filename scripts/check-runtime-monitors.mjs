import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

const ID = /^[A-Z]{1,4}-\d{2}$/;
const DECLARATION =
  /monitorProperty\(\s*["']([A-Z]{1,4}-\d{2})["']\s*,\s*(["'])([^"']*)\2/g;
const CHECK = /checkProperty\(\s*["']([A-Z]{1,4}-\d{2})["']/g;

export function parseMonitorManifest(text) {
  const payload = JSON.parse(text.replace(/^\uFEFF/, ""));
  const entries = payload?.monitors;
  if (!Array.isArray(entries) || entries.length === 0) {
    throw new TypeError("spec/runtime-monitors.json needs a non-empty monitors array");
  }
  const monitors = new Map();
  for (const [index, entry] of entries.entries()) {
    if (entry === null || typeof entry !== "object" || Array.isArray(entry)) {
      throw new TypeError(`monitors[${index}] must be an object`);
    }
    if (typeof entry.id !== "string" || !ID.test(entry.id)) {
      throw new TypeError(`monitors[${index}].id must look like P-01`);
    }
    if (typeof entry.module !== "string" || !entry.module.endsWith(".mjs")) {
      throw new TypeError(`${entry.id}: module must be an .mjs path`);
    }
    if (monitors.has(entry.id)) throw new TypeError(`duplicate monitor ${entry.id}`);
    monitors.set(entry.id, entry.module.replaceAll("\\", "/"));
  }
  return monitors;
}

export function scanSource(source) {
  const declared = new Map();
  for (const match of source.matchAll(DECLARATION)) declared.set(match[1], match[3]);
  const checked = new Set();
  for (const match of source.matchAll(CHECK)) checked.add(match[1]);
  return { declared, checked };
}

function walk(directory, root, files) {
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const full = join(directory, entry.name);
    if (entry.isDirectory()) {
      walk(full, root, files);
    } else if (entry.name.endsWith(".mjs") || entry.name.endsWith(".js")) {
      files.push(full.slice(root.length + 1).replaceAll("\\", "/"));
    }
  }
}

export function scanSources(root) {
  const files = [];
  const src = join(root, "src");
  if (existsSync(src)) walk(src, root, files);
  const sources = new Map();
  for (const file of files) {
    sources.set(file, scanSource(readFileSync(join(root, file), "utf8")));
  }
  return sources;
}

export function evaluateMonitors(monitors, properties, sources) {
  const failures = [];
  const byId = new Map(properties.map((property) => [property.id, property]));
  const declared = new Map();
  for (const [module, source] of sources) {
    for (const [id, statement] of source.declared) {
      if (declared.has(id)) {
        failures.push(`${id} is declared by both ${declared.get(id).module} and ${module}`);
        continue;
      }
      declared.set(id, { module, statement });
    }
  }

  for (const [id, module] of monitors) {
    const property = byId.get(id);
    if (property === undefined) {
      failures.push(`${id}: monitor has no property in spec/properties.json`);
      continue;
    }
    if (property.module !== module) {
      failures.push(`${id}: monitor module ${module} differs from the property module ${property.module}`);
    }
    const declaration = declared.get(id);
    if (declaration === undefined) {
      failures.push(`${id}: no monitorProperty call in src`);
      continue;
    }
    if (declaration.module !== module) {
      failures.push(`${id}: monitorProperty lives in ${declaration.module}, not ${module}`);
    }
    if (declaration.statement !== property.statement) {
      failures.push(`${id}: monitor statement drifted from spec/properties.json`);
    }
    if (!sources.get(module)?.checked.has(id)) {
      failures.push(`${id}: no checkProperty call in ${module}`);
    }
  }

  for (const [id, declaration] of declared) {
    if (!monitors.has(id)) {
      failures.push(`${id}: monitorProperty in ${declaration.module} is not in spec/runtime-monitors.json`);
    }
  }
  for (const [module, source] of sources) {
    for (const id of source.checked) {
      if (monitors.get(id) !== module) {
        failures.push(`${id}: checkProperty in ${module} is not backed by a monitor in that module`);
      }
    }
  }
  return failures;
}

function main() {
  const root = process.cwd();
  const manifestPath = join(root, "spec", "runtime-monitors.json");
  const propertiesPath = join(root, "spec", "properties.json");
  if (!existsSync(manifestPath)) {
    console.error("error: spec/runtime-monitors.json is missing");
    return 1;
  }
  if (!existsSync(propertiesPath)) {
    console.error("error: spec/properties.json is missing");
    return 1;
  }
  let monitors;
  let properties;
  try {
    monitors = parseMonitorManifest(readFileSync(manifestPath, "utf8"));
    const parsed = JSON.parse(readFileSync(propertiesPath, "utf8").replace(/^\uFEFF/, ""));
    properties = parsed?.properties ?? [];
  } catch (error) {
    console.error(`error: cannot parse the runtime monitor manifest: ${error.message}`);
    return 1;
  }
  const failures = evaluateMonitors(monitors, properties, scanSources(root));
  if (failures.length > 0) {
    for (const failure of failures) console.error(`error: ${failure}`);
    return 1;
  }
  console.log(`runtime monitor manifest holds (${monitors.size} monitors)`);
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
