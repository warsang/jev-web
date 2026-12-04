import { test } from "node:test";
import assert from "node:assert/strict";

import { inspect } from "./check-package-contents.mjs";

const base = ["package.json", "README.md", "LICENSE", "src/index.mjs", "src/chat/mount.mjs"];

test("a clean package passes", () => {
  assert.deepEqual(inspect(base), []);
});

test("bytecode, tests and tooling are rejected", () => {
  const failures = inspect([
    ...base,
    "python/__pycache__/reward.cpython-311.pyc",
    "python/tests/test_reward.py",
    "test/exports.test.mjs",
    "spec/invariants.json",
    "scripts/check-ontology.mjs",
    "fuzz/run.mjs",
    "infra/ci/coverage-baseline.json",
    "reports/coverage/coverage-summary.json",
    "src/index.mjs.map",
    ".finetune/run/adapter.bin",
    "publish.log",
  ]);
  assert.equal(failures.length, 11);
  for (const failure of failures) assert.ok(failure.includes("must not be published"));
});

test("a missing required file fails", () => {
  assert.deepEqual(inspect(["package.json", "src/index.mjs"]), [
    "README.md: required file is missing from the package",
    "LICENSE: required file is missing from the package",
  ]);
});
