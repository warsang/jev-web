import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

const BANNED = [
  { pattern: /__pycache__\//, reason: "python bytecode cache" },
  { pattern: /\.pyc$/, reason: "python bytecode" },
  { pattern: /^test\//, reason: "test sources" },
  { pattern: /^python\/tests\//, reason: "test sources" },
  { pattern: /^spec\//, reason: "assurance manifests" },
  { pattern: /^scripts\//, reason: "repository tooling" },
  { pattern: /^fuzz\//, reason: "fuzz targets" },
  { pattern: /^infra\//, reason: "CI policy" },
  { pattern: /^reports\//, reason: "generated reports" },
  { pattern: /\.map$/, reason: "source maps" },
  { pattern: /(?:^|\/)\.finetune/, reason: "training output" },
  { pattern: /\.log$/, reason: "run logs" },
];

const REQUIRED = ["package.json", "README.md", "LICENSE"];

export function inspect(entries) {
  const failures = [];
  for (const entry of entries) {
    for (const rule of BANNED) {
      if (rule.pattern.test(entry)) {
        failures.push(`${entry}: ${rule.reason} must not be published`);
        break;
      }
    }
  }
  for (const required of REQUIRED) {
    if (!entries.includes(required)) failures.push(`${required}: required file is missing from the package`);
  }
  return failures;
}

export function packEntries({ cwd = process.cwd() } = {}) {
  const npmCli = join(process.execPath, "..", "node_modules", "npm", "bin", "npm-cli.js");
  const command = existsSync(npmCli)
    ? [process.execPath, [npmCli, "pack", "--dry-run", "--json"]]
    : ["npm", ["pack", "--dry-run", "--json"]];
  const output = execFileSync(command[0], command[1], {
    cwd,
    encoding: "utf8",
    shell: command[0] === "npm" && process.platform === "win32",
  });
  const payload = JSON.parse(output);
  const files = payload[0]?.files ?? [];
  return files.map((file) => file.path.replaceAll("\\", "/"));
}

function main() {
  let entries;
  try {
    entries = packEntries();
  } catch (error) {
    console.error(`error: npm pack --dry-run failed: ${error.message}`);
    return 1;
  }
  const failures = inspect(entries);
  if (failures.length > 0) {
    for (const failure of failures) console.error(`error: ${failure}`);
    return 1;
  }
  console.log(`package contents hold (${entries.length} files)`);
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
