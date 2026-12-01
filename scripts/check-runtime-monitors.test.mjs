import { test } from "node:test";
import assert from "node:assert/strict";

import {
  evaluateMonitors,
  parseMonitorManifest,
  scanSource,
} from "./check-runtime-monitors.mjs";

const properties = [{ id: "P-01", statement: "a property holds", module: "src/a.mjs" }];
const declaration =
  'monitorProperty("P-01", "a property holds", (value) => value === 1);\ncheckProperty("P-01", 1);\n';

test("parseMonitorManifest reads unique monitors", () => {
  const monitors = parseMonitorManifest(
    JSON.stringify({ monitors: [{ id: "P-01", module: "src/a.mjs" }] }),
  );
  assert.equal(monitors.get("P-01"), "src/a.mjs");
  assert.throws(() => parseMonitorManifest("{}"), /non-empty monitors/);
  assert.throws(
    () =>
      parseMonitorManifest(
        JSON.stringify({
          monitors: [
            { id: "P-01", module: "src/a.mjs" },
            { id: "P-01", module: "src/b.mjs" },
          ],
        }),
      ),
    /duplicate monitor/,
  );
});

test("scanSource finds declarations and checks", () => {
  const source = scanSource(declaration);
  assert.deepEqual([...source.declared], [["P-01", "a property holds"]]);
  assert.deepEqual([...source.checked], ["P-01"]);
});

test("evaluateMonitors accepts a complete monitor", () => {
  const monitors = new Map([["P-01", "src/a.mjs"]]);
  const sources = new Map([["src/a.mjs", scanSource(declaration)]]);
  assert.deepEqual(evaluateMonitors(monitors, properties, sources), []);
});

test("evaluateMonitors fails on a missing check, drift or an unregistered monitor", () => {
  const monitors = new Map([["P-01", "src/a.mjs"]]);

  const unchecked = new Map([
    ["src/a.mjs", scanSource('monitorProperty("P-01", "a property holds", () => true);\n')],
  ]);
  assert.match(evaluateMonitors(monitors, properties, unchecked).join("\n"), /no checkProperty/);

  const drifted = new Map([
    ["src/a.mjs", scanSource('monitorProperty("P-01", "drifted", () => true);\ncheckProperty("P-01", 1);\n')],
  ]);
  assert.match(evaluateMonitors(monitors, properties, drifted).join("\n"), /statement drifted/);

  const extra = new Map([
    ["src/a.mjs", scanSource(`${declaration}monitorProperty("P-02", "extra", () => true);\n`)],
  ]);
  assert.match(evaluateMonitors(monitors, properties, extra).join("\n"), /not in spec\/runtime-monitors/);

  const stray = new Map([
    ["src/a.mjs", scanSource(`${declaration}checkProperty("P-03", 3);\n`)],
  ]);
  assert.match(evaluateMonitors(monitors, properties, stray).join("\n"), /not backed by a monitor/);
});
