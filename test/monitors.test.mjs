process.env.DIAG_RUNTIME_MONITORS = "1";

const { monitorProperty, checkProperty, listMonitors, PropertyViolation } = await import(
  "../src/assurance/monitors.mjs"
);

import { test } from "node:test";
import assert from "node:assert/strict";

test("a registered monitor accepts a conforming value", () => {
  monitorProperty("T-01", "the value is one", (value) => value === 1);
  assert.equal(checkProperty("T-01", 1), 1);
  assert.deepEqual(listMonitors().map((monitor) => monitor.id), ["T-01"]);
});

test("a violating value raises PropertyViolation with the property identity", () => {
  assert.throws(
    () => checkProperty("T-01", 2),
    (error) =>
      error instanceof PropertyViolation &&
      error.id === "T-01" &&
      error.statement === "the value is one" &&
      /property T-01 violated/.test(error.message),
  );
});

test("an unregistered property and an invalid predicate are rejected", () => {
  assert.throws(() => checkProperty("T-99", 1), /runtime monitor T-99 is not registered/);
  assert.throws(() => monitorProperty("T-02", "broken", null), /needs a predicate/);
});
