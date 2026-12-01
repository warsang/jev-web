import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import process from "node:process";

const manifest = JSON.parse(readFileSync("spec/properties.json", "utf8").replace(/^\uFEFF/, ""));
const files = [...new Set(manifest.properties.map((property) => property.test))];
if (files.length === 0) {
  console.error("error: spec/properties.json lists no property tests");
  process.exit(1);
}
const result = spawnSync(process.execPath, ["--test", ...files], { stdio: "inherit" });
process.exit(result.status ?? 1);
