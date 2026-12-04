import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

export const SEVERITY = { error: 2, warning: 1 };

export function parseRules(text) {
  const payload = JSON.parse(text.replace(/^\uFEFF/, ""));
  const rules = payload?.rules;
  if (rules === null || typeof rules !== "object" || Array.isArray(rules)) {
    throw new TypeError("spec/invariants.json needs a rules object");
  }
  const ids = new Set();
  return Object.entries(rules).map(([id, rule]) => {
    if (!/^[A-Z]{1,4}-\d{2}$/.test(id)) throw new TypeError(`rule id ${id} must look like INV-01`);
    if (ids.has(id)) throw new TypeError(`duplicate rule ${id}`);
    ids.add(id);
    if (typeof rule.statement !== "string" || rule.statement.trim() === "") {
      throw new TypeError(`${id}: statement must be a non-empty string`);
    }
    if (rule.kind !== "forbid" && rule.kind !== "require") {
      throw new TypeError(`${id}: kind must be forbid or require`);
    }
    if (!Array.isArray(rule.paths) || rule.paths.length === 0) {
      throw new TypeError(`${id}: paths must be a non-empty array`);
    }
    if (typeof rule.pattern !== "string" || rule.pattern.length === 0) {
      throw new TypeError(`${id}: pattern must be a non-empty string`);
    }
    if (typeof rule.message !== "string" || rule.message.trim() === "") {
      throw new TypeError(`${id}: message must be a non-empty string`);
    }
    try {
      new RegExp(rule.pattern);
    } catch (error) {
      throw new TypeError(`${id}: pattern does not compile (${error.message})`, { cause: error });
    }
    const allow = rule.allow ?? [];
    if (!Array.isArray(allow)) throw new TypeError(`${id}: allow must be an array`);
    if (rule.sameFamilyExempt !== undefined && typeof rule.sameFamilyExempt !== "boolean") {
      throw new TypeError(`${id}: sameFamilyExempt must be a boolean`);
    }
    return {
      id,
      statement: rule.statement,
      kind: rule.kind,
      paths: rule.paths,
      pattern: rule.pattern,
      message: rule.message,
      allow,
      sameFamilyExempt: rule.sameFamilyExempt === true,
    };
  });
}

const SKIP = new Set(["node_modules", "dist", "dist-dev", "dist-demo", "export", "reports", "coverage", ".git", ".stryker-tmp"]);

function walk(directory, files) {
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    if (SKIP.has(entry.name)) continue;
    const full = join(directory, entry.name);
    if (entry.isDirectory()) walk(full, files);
    else if (/\.(?:mjs|cjs|js|jsx)$/.test(entry.name)) files.push(full);
  }
}

function globToRegExp(pattern) {
  const DOUBLE_SLASH_STAR = String.fromCharCode(1);
  const DOUBLE_STAR = String.fromCharCode(2);
  const escaped = pattern
    .replaceAll("\\", "/")
    .replace(/[.+^${}()|[\]]/g, "\\$&")
    .replace(/\*\*\//g, DOUBLE_SLASH_STAR)
    .replace(/\*\*/g, DOUBLE_STAR)
    .replace(/\*/g, "[^/]*")
    .split(DOUBLE_SLASH_STAR)
    .join("(?:.*/)?")
    .split(DOUBLE_STAR)
    .join(".*");
  return new RegExp(`^${escaped}$`);
}

export function listFiles(root, scopes) {
  const files = new Set();
  for (const scope of scopes) {
    if (scope.includes("*")) {
      const segments = scope.replaceAll("\\", "/").split("/");
      const base = [];
      for (const segment of segments) {
        if (segment.includes("*")) break;
        base.push(segment);
      }
      const start = join(root, ...base);
      if (!existsSync(start)) continue;
      const collected = [];
      walk(start, collected);
      for (const file of collected) {
        const rel = relative(root, file).replaceAll("\\", "/");
        if (globToRegExp(scope).test(rel)) files.add(rel);
      }
      continue;
    }
    const full = join(root, scope);
    if (!existsSync(full)) continue;
    if (statSync(full).isDirectory()) {
      const collected = [];
      walk(full, collected);
      for (const file of collected) files.add(relative(root, file).replaceAll("\\", "/"));
    } else if (/\.[mc]?jsx?$/.test(full)) {
      files.add(relative(root, full).replaceAll("\\", "/"));
    }
  }
  return [...files].sort();
}

export function checkRule(rule, root, files) {
  const regex = new RegExp(rule.pattern);
  const allow = rule.allow.map(globToRegExp);
  const violations = [];
  const scoped = files.filter((file) => rule.paths.some((scope) => globToRegExp(scope).test(file)));
  if (scoped.length === 0) {
    return [{ rule: rule.id, file: "-", line: 0, message: "no files matched the rule scopes" }];
  }
  for (const file of scoped) {
    if (allow.some((pattern) => pattern.test(file))) continue;
    const text = readFileSync(join(root, file), "utf8");
    const lines = text.split(/\r?\n/);
    let hits = 0;
    for (const [index, line] of lines.entries()) {
      if (!regex.test(line)) continue;
      if (rule.sameFamilyExempt && isSameFamily(file, line)) continue;
      hits += 1;
      if (rule.kind === "forbid") {
        violations.push({ rule: rule.id, file, line: index + 1, message: rule.message });
      }
    }
    if (rule.kind === "require" && hits === 0) {
      violations.push({ rule: rule.id, file, line: 0, message: rule.message });
    }
  }
  return violations;
}

function familyOf(file) {
  const match = file.match(/^src\/([^/]+?)(?:\.[^/]+)?(?:\/|$)/);
  return match?.[1] ?? null;
}

function isSameFamily(file, line) {
  const own = familyOf(file);
  if (own === null) return false;
  const target = line.match(/from "\.\/([^/"']+)/)?.[1];
  return target !== undefined && target === own;
}

function main() {
  const root = process.cwd();
  const specPath = join(root, "spec", "invariants.json");
  if (!existsSync(specPath)) {
    console.error("error: spec/invariants.json is missing");
    return 1;
  }
  let rules;
  try {
    rules = parseRules(readFileSync(specPath, "utf8"));
  } catch (error) {
    console.error(`error: cannot parse spec/invariants.json: ${error.message}`);
    return 1;
  }
  const scopes = [...new Set(rules.flatMap((rule) => rule.paths))];
  const files = listFiles(root, scopes);
  const violations = rules.flatMap((rule) => checkRule(rule, root, files));
  if (violations.length > 0) {
    for (const violation of violations) {
      const where = violation.line > 0 ? `${violation.file}:${violation.line}` : violation.file;
      console.error(`error: ${violation.rule} ${where}: ${violation.message}`);
    }
    return 1;
  }
  console.log(`${rules.length} invariants hold across ${files.length} files`);
  return 0;
}

export function lintFixture(root) {
  return execFileSync(process.execPath, ["scripts/check-invariants.mjs"], { cwd: root, encoding: "utf8" });
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
