import { test } from "node:test";
import assert from "node:assert/strict";

import {
  MINIMUM_SCORE,
  effectiveFloor,
  evaluateScores,
  formatTable,
  parseBaseline,
} from "./check-desloppify.mjs";

const baseline = (programs, exemptions) =>
  JSON.stringify({
    programs,
    ...(exemptions === undefined ? {} : { _exemptions: exemptions }),
  });

test("effectiveFloor raises a stale floor to the minimum", () => {
  assert.equal(MINIMUM_SCORE, 80);
  assert.equal(effectiveFloor(72), 80);
  assert.equal(effectiveFloor(80), 80);
  assert.equal(effectiveFloor(93), 93);
  assert.throws(() => effectiveFloor(Number.NaN), /finite number/);
});

test("parseBaseline reads programs and exemptions", () => {
  const parsed = parseBaseline(
    baseline(
      {
        web: {
          path: ".",
          language: "javascript",
          floor: 84,
          dimensions: { "Code quality": 70, Security: 98 },
        },
      },
      { docs: { reason: "no code" } },
    ),
  );
  assert.deepEqual(parsed.programs.get("web"), {
    path: ".",
    language: "javascript",
    floor: 84,
    dimensions: new Map([
      ["Code quality", 70],
      ["Security", 98],
    ]),
  });
  assert.equal(parsed.exemptions.get("docs").reason, "no code");
});

test("parseBaseline rejects malformed input", () => {
  assert.throws(() => parseBaseline("[]"), /JSON object/);
  assert.throws(() => parseBaseline("{}"), /programs must be/);
  assert.throws(
    () => parseBaseline(baseline({ web: { path: "", language: "javascript", floor: 80 } })),
    /path must be/,
  );
  assert.throws(
    () => parseBaseline(baseline({ web: { path: ".", language: "ruby", floor: 80 } })),
    /language must be/,
  );
  assert.throws(
    () => parseBaseline(baseline({ web: { path: ".", language: "javascript", floor: "high" } })),
    /finite number/,
  );
  assert.throws(
    () => parseBaseline(baseline({}, { docs: { reason: " " } })),
    /non-empty reason/,
  );
  assert.throws(
    () =>
      parseBaseline(
        baseline({ web: { path: ".", language: "javascript", floor: 80, dimensions: { smell: "bad" } } }),
      ),
    /dimension smell floor/,
  );
});

test("evaluateScores enforces the dimension ratchet", () => {
  const result = {
    program: "web",
    score: 90,
    floor: 88,
    dimensions: new Map([["Code quality", 69.9]]),
    dimensionFloors: new Map([["Code quality", 70]]),
  };
  assert.match(
    evaluateScores([result], { enforceDimensions: true }).join("\n"),
    /Code quality score 69\.9 is below its floor 70/,
  );
  assert.deepEqual(
    evaluateScores([
      {
        ...result,
        dimensions: new Map([["Code quality", 72]]),
      },
    ], { enforceDimensions: true }),
    [],
  );
  assert.deepEqual(
    evaluateScores([
      {
        ...result,
        dimensions: new Map(),
      },
    ]),
    [],
  );
});

test("evaluateScores enforces the ratchet and the minimum", () => {
  assert.deepEqual(evaluateScores([{ program: "web", score: 84, floor: 84 }]), []);
  assert.match(
    evaluateScores([{ program: "web", score: 83.9, floor: 84 }]).join("\n"),
    /below the recorded floor/,
  );
  assert.match(
    evaluateScores([{ program: "web", score: 79.9, floor: 75 }]).join("\n"),
    /below the 80-point minimum/,
  );
  assert.match(
    evaluateScores([{ program: "web", score: Number.NaN, floor: 80 }]).join("\n"),
    /no numeric objective score/,
  );
});

test("formatTable marks a drop", () => {
  const table = formatTable([
    { program: "ok-app", score: 91.2, floor: 90 },
    { program: "down-app", score: 79.4, floor: 80 },
  ]);
  assert.match(table, /ok-app\s+91\.2\s+90\s+ok/);
  assert.match(table, /down-app\s+79\.4\s+80\s+DROP/);
});

test("formatTable includes the dimension ratchet", () => {
  const table = formatTable([
    {
      program: "web",
      score: 90,
      floor: 88,
      dimensions: new Map([["Code quality", 71.2]]),
      dimensionFloors: new Map([["Code quality", 70]]),
    },
  ]);
  assert.match(table, /web\s+Code quality\s+71\.2\s+70\s+ok/);
});
