import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";

import {
  compare,
  declaredSubpaths,
  parseContract,
  resolveSubpathModule,
} from "./check-api-contract.mjs";

function fixture(files) {
  const root = mkdtempSync(join(tmpdir(), "api-contract-"));
  for (const [name, content] of Object.entries(files)) {
    const full = join(root, name);
    mkdirSync(join(full, ".."), { recursive: true });
    writeFileSync(full, content);
  }
  return root;
}

const contract = (entrypoints) => JSON.stringify({ entrypoints });

test("parseContract validates entrypoints", () => {
  const parsed = parseContract(
    contract({ ".": { module: "./src/index.mjs", exports: ["a", "b"] } }),
  );
  assert.deepEqual([...parsed.get(".").exports], ["a", "b"]);
  assert.equal(parsed.get(".").module, "./src/index.mjs");

  assert.throws(() => parseContract("{}"), /entrypoints object/);
  assert.throws(() => parseContract(contract({ ".": { module: "src/index.mjs", exports: ["a"] } })), /relative path/);
  assert.throws(() => parseContract(contract({ ".": { module: "./a.mjs", exports: [] } })), /non-empty array/);
  assert.throws(() => parseContract(contract({ ".": { module: "./a.mjs", exports: ["a", "a"] } })), /duplicate export/);
  assert.throws(() => parseContract(contract({ ".": { module: "./a.mjs", exports: [" "] } })), /non-empty string/);
});

test("declaredSubpaths reads both export shapes and ignores package.json", () => {
  assert.deepEqual([...declaredSubpaths({ exports: "./src/index.mjs" })], ["."]);
  assert.equal(declaredSubpaths({ exports: { "./package.json": "./package.json" } }).size, 0);
  assert.deepEqual(
    [...declaredSubpaths({ exports: { ".": "./a.mjs", "./chat": "./b.mjs", "./package.json": "./x" } })],
    [".", "./chat"],
  );
  assert.deepEqual(
    [...declaredSubpaths({ exports: { import: "./a.mjs", default: "./a.mjs" } })],
    ["."],
  );
  assert.equal(declaredSubpaths({}).size, 0);
});

test("a conditional export resolves its import or default target", () => {
  const pkg = {
    exports: {
      ".": { types: "./t.d.ts", import: "./a.mjs", default: "./a.mjs" },
      "./chat": "./b.mjs",
    },
  };
  assert.equal(resolveSubpathModule(pkg, "."), "./a.mjs");
  assert.equal(resolveSubpathModule(pkg, "./chat"), "./b.mjs");
  assert.equal(resolveSubpathModule(pkg, "./missing"), null);
});

test("compare reports both directions", () => {
  const result = compare(new Set(["a", "b"]), ["a", "c", "default"], ".");
  assert.deepEqual(result.missingInRuntime, ["b"]);
  assert.deepEqual(result.undocumented, ["c"]);
  assert.equal(result.subpath, ".");
});

test("the contract and package.json must agree", async () => {
  const root = fixture({
    "package.json": JSON.stringify({ exports: { ".": "./src/index.mjs" } }),
    "src/index.mjs": "export const a = 1;\nexport const b = 2;\n",
    "spec/api-contract.json": contract({ ".": { module: "./src/index.mjs", exports: ["a"] } }),
  });
  try {
    const pkg = JSON.parse((await import("node:fs")).readFileSync(join(root, "package.json"), "utf8"));
    const declared = declaredSubpaths(pkg);
    const parsed = parseContract((await import("node:fs")).readFileSync(join(root, "spec", "api-contract.json"), "utf8"));
    for (const subpath of declared) assert.ok(parsed.has(subpath));
    const loaded = await import(`file://${join(root, "src/index.mjs").replaceAll("\\", "/")}`);
    const result = compare(parsed.get(".").exports, Object.keys(loaded), ".");
    assert.deepEqual(result.missingInRuntime, []);
    assert.deepEqual(result.undocumented, ["b"]);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
