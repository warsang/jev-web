import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import assert from "node:assert/strict";

import {
  evaluateManifest,
  extractTests,
  parseManifest,
  propertyFiles,
} from "./check-properties.mjs";

function fixture() {
  const root = mkdtempSync(join(tmpdir(), "jev-properties-"));
  mkdirSync(join(root, "spec", "properties"), { recursive: true });
  mkdirSync(join(root, "src"), { recursive: true });
  writeFileSync(join(root, "src", "a.mjs"), "export const a = 1;\n");
  writeFileSync(
    join(root, "spec", "properties", "a.property.test.mjs"),
    'test("[P-01] a property holds", () => {});\n',
  );
  return root;
}

const manifest = (overrides = {}) =>
  JSON.stringify({
    properties: [
      {
        id: "P-01",
        statement: "a property holds",
        module: "src/a.mjs",
        test: "spec/properties/a.property.test.mjs",
        ...overrides,
      },
    ],
  });

test("a registered property with a matching test passes", () => {
  const root = fixture();
  try {
    const properties = parseManifest(manifest());
    assert.deepEqual(evaluateManifest(properties, root), []);
    assert.deepEqual(propertyFiles(root), ["spec/properties/a.property.test.mjs"]);
    assert.deepEqual(extractTests('test("[P-01] holds", () => {});'), {
      titles: ["[P-01] holds"],
      banned: false,
    });
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("parseManifest rejects malformed entries", () => {
  assert.throws(() => parseManifest("{}"), /non-empty properties/);
  assert.throws(() => parseManifest(manifest({ id: "P1" })), /look like P-01/);
  assert.throws(() => parseManifest(manifest({ statement: " " })), /non-empty string/);
  assert.throws(() => parseManifest(manifest({ module: "src/a.ts" })), /\.mjs path/);
  assert.throws(() => parseManifest(manifest({ test: "test/a.test.mjs" })), /property\.test\.mjs/);
  assert.throws(
    () =>
      parseManifest(
        JSON.stringify({
          properties: [
            { id: "P-01", statement: "x", module: "src/a.mjs", test: "spec/properties/a.property.test.mjs" },
            { id: "P-01", statement: "y", module: "src/a.mjs", test: "spec/properties/a.property.test.mjs" },
          ],
        }),
      ),
    /duplicate property id/,
  );
});

test("evaluateManifest fails on drift, a missing file or an unregistered test", () => {
  const root = fixture();
  try {
    const drifted = parseManifest(manifest({ statement: "something else" }));
    assert.match(evaluateManifest(drifted, root).join("\n"), /statement drifted/);

    const missing = parseManifest(manifest({ test: "spec/properties/missing.property.test.mjs" }));
    assert.match(evaluateManifest(missing, root).join("\n"), /does not exist/);

    writeFileSync(
      join(root, "spec", "properties", "extra.property.test.mjs"),
      'test("[P-02] extra", () => {});\n',
    );
    const unregistered = evaluateManifest(parseManifest(manifest()), root);
    assert.match(unregistered.join("\n"), /extra\.property\.test\.mjs is not registered/);
    assert.match(unregistered.join("\n"), /P-02 is not registered/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("evaluateManifest rejects skipped and misnamed tests", () => {
  const root = fixture();
  try {
    writeFileSync(
      join(root, "spec", "properties", "a.property.test.mjs"),
      'test.skip("[P-01] a property holds", () => {});\n',
    );
    assert.match(evaluateManifest(parseManifest(manifest()), root).join("\n"), /may not be skipped/);

    writeFileSync(
      join(root, "spec", "properties", "a.property.test.mjs"),
      'test("a property holds", () => {});\n',
    );
    assert.match(evaluateManifest(parseManifest(manifest()), root).join("\n"), /must be named/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
