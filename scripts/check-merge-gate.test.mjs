import { test } from "node:test";
import assert from "node:assert/strict";

import { REQUIRED_CHECKS, evaluatePullRequest, latest } from "./check-merge-gate.mjs";

const greenCheck = (name, extra = {}) => ({
  name,
  status: "COMPLETED",
  conclusion: "SUCCESS",
  startedAt: "2026-01-01T00:00:00Z",
  ...extra,
});

function greenPr(overrides = {}) {
  return {
    number: 12,
    title: "a change",
    state: "OPEN",
    mergeable: "MERGEABLE",
    statusCheckRollup: REQUIRED_CHECKS.map((name) => greenCheck(name)),
    ...overrides,
  };
}

test("a pull request with every required check green passes", () => {
  const result = evaluatePullRequest(greenPr());
  assert.equal(result.ok, true);
  assert.match(result.lines.join("\n"), /ok\s+test: SUCCESS/);
});

test("a missing required check fails", () => {
  const pr = greenPr({ statusCheckRollup: [greenCheck("test")] });
  const result = evaluatePullRequest(pr);
  assert.equal(result.ok, false);
  assert.match(result.lines.join("\n"), /FAIL required mutation gate: missing/);
});

test("a pending or failed check fails even when it is not required", () => {
  const pending = greenPr({
    statusCheckRollup: [...greenPr().statusCheckRollup, greenCheck("optional", { status: "IN_PROGRESS" })],
  });
  assert.equal(evaluatePullRequest(pending).ok, false);

  const failed = greenPr({
    statusCheckRollup: greenPr().statusCheckRollup.map((check) =>
      check.name === "test" ? { ...check, conclusion: "FAILURE" } : check,
    ),
  });
  const result = evaluatePullRequest(failed);
  assert.equal(result.ok, false);
  assert.match(result.lines.join("\n"), /FAIL required test: FAILURE/);
});

test("a closed or conflicting pull request fails", () => {
  assert.equal(evaluatePullRequest(greenPr({ state: "MERGED" })).ok, false);
  assert.equal(evaluatePullRequest(greenPr({ mergeable: "CONFLICTING" })).ok, false);
  assert.equal(evaluatePullRequest(greenPr({ statusCheckRollup: [] })).ok, false);
});

test("a matrix job family satisfies its required check", () => {
  const pr = greenPr({
    statusCheckRollup: [
      greenCheck("test (20)"),
      greenCheck("test (22)"),
      ...REQUIRED_CHECKS.filter((name) => name !== "test").map((name) => greenCheck(name)),
    ],
  });
  const result = evaluatePullRequest(pr);
  assert.equal(result.ok, true);
  assert.doesNotMatch(result.lines.join("\n"), /FAIL required test/);
});

test("a failed matrix leg fails the gate even when the other leg is green", () => {
  const pr = greenPr({
    statusCheckRollup: [
      greenCheck("test (20)"),
      greenCheck("test (22)", { conclusion: "FAILURE" }),
      ...REQUIRED_CHECKS.filter((name) => name !== "test").map((name) => greenCheck(name)),
    ],
  });
  const result = evaluatePullRequest(pr);
  assert.equal(result.ok, false);
});

test("the latest run of a check is the one evaluated", () => {
  const rollup = [
    greenCheck("test", { startedAt: "2026-01-01T00:00:00Z", conclusion: "FAILURE" }),
    greenCheck("test", { startedAt: "2026-01-02T00:00:00Z", conclusion: "SUCCESS" }),
  ];
  assert.equal(latest(rollup, "test").conclusion, "SUCCESS");
  assert.equal(latest(rollup, "absent"), null);
});

test("a status context uses its own state vocabulary", () => {
  const pr = greenPr({
    statusCheckRollup: [
      ...greenPr().statusCheckRollup,
      { __typename: "StatusContext", context: "external", state: "PENDING" },
    ],
  });
  assert.equal(evaluatePullRequest(pr).ok, false);
});
