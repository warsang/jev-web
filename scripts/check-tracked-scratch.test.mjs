import { test } from "node:test";

import assert from "node:assert/strict";

import { offenders } from "./check-tracked-scratch.mjs";

test("generated and scratch files are rejected", () => {
  const hits = offenders([
    "hf-upload.log",
    "src/reward.py.bak",
    "python/__pycache__/reward.pyc",
    ".finetune-05b/run/adapter.bin",
    "dist-demo/assets/app.js",
    "reports/coverage/coverage-summary.json",
    ".desloppify/state-javascript.json",
    "scorecard.png",
    "node_modules/left-pad/index.js",
    "src/chat/SiteChat.js.copy",
  ]);
  assert.equal(hits.length, 9);
  for (const hit of hits) assert.ok(hit.reason.length > 0);
});

test("source, docs and configuration are allowed", () => {
  assert.deepEqual(
    offenders([
      "src/index.mjs",
      "python/reward.py",
      "docs/assurance.md",
      "spec/invariants.json",
      ".desloppify/config.json",
      "test/fixtures/vega-protocol.json",
    ]),
    [],
  );
});

test("a nested path is matched, not just the basename", () => {
  assert.equal(offenders(["packages/app/dist-demo/x.js"]).length, 1);
  assert.equal(offenders(["deep/nested/node_modules/x.js"]).length, 1);
});
