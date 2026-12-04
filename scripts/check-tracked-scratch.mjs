import { execFileSync } from "node:child_process";
import process from "node:process";
import { pathToFileURL } from "node:url";

const FORBIDDEN = [
  { pattern: /(?:^|\/)\.finetune[^/]*\//, reason: "generated training output" },
  { pattern: /(?:^|\/)dist-demo\//, reason: "generated demo output" },
  { pattern: /(?:^|\/)reports\//, reason: "generated assurance reports" },
  { pattern: /(?:^|\/)coverage\//, reason: "generated coverage output" },
  { pattern: /(?:^|\/)\.stryker-tmp\//, reason: "mutation sandbox" },
  { pattern: /__pycache__\//, reason: "python bytecode cache" },
  { pattern: /\.pyc$/, reason: "python bytecode" },
  { pattern: /(?:^|\/)node_modules\//, reason: "installed dependencies" },
  { pattern: /^\.desloppify\/(?:state-|query\.|plan\.|progression)/, reason: "desloppify runtime state" },
  { pattern: /scorecard\.png$/, reason: "generated badge" },
  { pattern: /\.log$/, reason: "run log, belongs in reports/ or docs/" },
  { pattern: /\.bak$/, reason: "editor backup" },
  { pattern: /(?:^|\/)[^/]+\.copy\./, reason: "editor copy" },
];

export function offenders(paths) {
  const hits = [];
  for (const path of paths) {
    for (const rule of FORBIDDEN) {
      if (rule.pattern.test(path)) {
        hits.push({ path, reason: rule.reason });
        break;
      }
    }
  }
  return hits;
}

function trackedFiles() {
  return execFileSync("git", ["ls-files"], { encoding: "utf8" })
    .split(/\r?\n/)
    .filter((line) => line.trim() !== "");
}

function main() {
  const hits = offenders(trackedFiles());
  if (hits.length > 0) {
    for (const hit of hits) console.error(`error: tracked ${hit.path} — ${hit.reason}`);
    console.error("error: these files are generated; remove them and add a .gitignore rule");
    return 1;
  }
  console.log("no generated or scratch files are tracked");
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
