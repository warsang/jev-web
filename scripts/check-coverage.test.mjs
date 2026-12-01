import { test } from "node:test";
import assert from "node:assert/strict";

import {
  MINIMUM_COVERAGE,
  evaluateCoverage,
  formatTable,
  parseBaseline,
} from "./check-coverage.mjs";

const floors = { lines: 89, branches: 77, functions: 91, statements: 89 };
const total = (values) =>
  Object.fromEntries(Object.entries(values).map(([metric, pct]) => [metric, { pct }]));

test("parseBaseline requires every metric floor", () => {
  assert.deepEqual(parseBaseline(JSON.stringify(floors)), floors);
  assert.throws(() => parseBaseline(JSON.stringify({ lines: 90 })), /branches/);
  assert.throws(
    () => parseBaseline(JSON.stringify({ ...floors, functions: "high" })),
    /functions/,
  );
});

test("evaluateCoverage raises a stale floor to the minimum", () => {
  assert.equal(MINIMUM_COVERAGE, 80);
  const result = evaluateCoverage(total({ ...floors, branches: 79.4 }), { ...floors, branches: 60 });
  assert.equal(result.length, 1);
  assert.match(result[0], /branches: 79\.40% is below the 80% floor/);
});

test("evaluateCoverage enforces the recorded floors", () => {
  assert.deepEqual(
    evaluateCoverage(total({ lines: 91, branches: 80, functions: 93, statements: 91 }), floors),
    [],
  );
  const failures = evaluateCoverage(
    total({ lines: 88.9, branches: 80.1, functions: 93, statements: 91 }),
    floors,
  );
  assert.equal(failures.length, 1);
  assert.match(failures[0], /lines: 88\.90% is below the 89% floor/);
});

test("evaluateCoverage rejects a missing measurement", () => {
  const failures = evaluateCoverage({ lines: { pct: 90 } }, floors);
  assert.equal(failures.length, 3);
  assert.match(failures.join("\n"), /no measured percentage/);
});

test("formatTable marks a drop", () => {
  const table = formatTable(total({ lines: 91, branches: 79.1, functions: 93, statements: 91 }), floors);
  assert.match(table, /branches\s+79\.10%\s+80%\s+DROP/);
  assert.match(table, /lines\s+91\.00%\s+89%\s+ok/);
});
