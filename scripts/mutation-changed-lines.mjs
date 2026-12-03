import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";

const config = JSON.parse(readFileSync(".stryker.config.json", "utf8").replace(/^\uFEFF/, ""));
const scoped = Array.isArray(config.mutate) ? config.mutate : [];
if (scoped.length === 0) {
  console.error("error: .stryker.config.json declares no mutate scope");
  process.exit(1);
}

const base = process.env.MUTATION_BASE ?? "origin/main";
const diff = spawnSync("git", ["diff", "--unified=0", "--no-color", `${base}...HEAD`, "--", ...scoped], {
  encoding: "utf8",
});
if (diff.error) {
  console.error(`error: git diff failed: ${diff.error.message}`);
  process.exit(1);
}
if (diff.status !== 0) {
  console.error(`error: git diff against ${base} failed: ${String(diff.stderr).trim()}`);
  process.exit(1);
}

const ranges = new Map();
let file = null;
for (const line of diff.stdout.split(/\r?\n/)) {
  if (line.startsWith("+++ b/")) {
    file = line.slice(6);
    continue;
  }
  if (line.startsWith("+++ /dev/null")) {
    file = null;
    continue;
  }
  if (file === null || !line.startsWith("@@")) continue;
  const match = /^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@/.exec(line);
  if (match === null) continue;
  const start = Number(match[1]);
  const count = match[2] === undefined ? 1 : Number(match[2]);
  if (count === 0) continue;
  if (!ranges.has(file)) ranges.set(file, []);
  ranges.get(file).push([start, start + count - 1]);
}

if (ranges.size === 0) {
  console.log(`mutation gate: no changed lines in the scoped modules against ${base}`);
  process.exit(0);
}

const merged = [];
for (const [path, list] of ranges) {
  list.sort((left, right) => left[0] - right[0]);
  let current = null;
  for (const [start, end] of list) {
    if (current !== null && start <= current[1] + 1) {
      current[1] = Math.max(current[1], end);
    } else {
      current = [start, end];
      merged.push([path, current]);
    }
  }
}

const args = ["run"];
for (const [path, [start, end]] of merged) {
  args.push("--mutate", `${path}:${start}-${end}`);
}
console.log(`mutation gate: ${merged.length} changed range(s) against ${base}`);

const stryker = join("node_modules", "@stryker-mutator", "core", "bin", "stryker.js");
const result = spawnSync(process.execPath, [stryker, ...args], { stdio: "inherit" });
process.exit(result.status ?? 1);
