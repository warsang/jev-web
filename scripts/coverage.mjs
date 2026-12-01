import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readdirSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";

const reportDir = join(process.cwd(), "reports", "coverage");
mkdirSync(reportDir, { recursive: true });

const testFiles = [
  ...readdirSync(join(process.cwd(), "test"))
    .filter((name) => name.endsWith(".test.mjs"))
    .map((name) => join("test", name)),
  ...readdirSync(join(process.cwd(), "spec", "properties"))
    .filter((name) => name.endsWith(".test.mjs"))
    .map((name) => join("spec", "properties", name)),
];

const c8 = join(process.cwd(), "node_modules", "c8", "bin", "c8.js");
if (!existsSync(c8)) {
  console.error("error: c8 is not installed; run npm ci");
  process.exit(1);
}

const args = [
  c8,
  "--all",
  "--src",
  "src",
  "--reporter=json-summary",
  "--reporter=text-summary",
  "--report-dir",
  reportDir,
  process.execPath,
  "--test",
  ...testFiles,
];

const result = spawnSync(process.execPath, args, {
  stdio: "inherit",
  env: { ...process.env, DIAG_RUNTIME_MONITORS: "1" },
});
if (result.error) {
  console.error(`error: ${result.error.message}`);
  process.exit(1);
}
process.exit(result.status ?? 1);
