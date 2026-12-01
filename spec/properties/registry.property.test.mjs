import { test } from "node:test";
import assert from "node:assert/strict";
import fc from "fast-check";

import {
  registerDecisionFamily,
  createDecisionRuntime,
  listDecisionFamilies,
  getDecisionFamily,
} from "../../src/registry.mjs";

const NUM_RUNS = Number(process.env.FAST_CHECK_NUM_RUNS ?? 100);
const RUNS = { numRuns: NUM_RUNS };

const BUILT_INS = [
  "open-jev",
  "laya",
  "strands-decider",
  "bekko",
  "decision2",
  "kev",
  "vega",
  "clef",
  "decision3",
];

test("[P-22] the nine built-in decision families are registered", () => {
  const registered = listDecisionFamilies();
  assert.equal(BUILT_INS.length, 9);
  for (const id of BUILT_INS) {
    assert.ok(registered.includes(id), `${id} must be registered`);
    assert.equal(typeof getDecisionFamily(id)?.create, "function");
  }
});

test("[P-23] runtime creation falls back in order and reports every failure", async () => {
  const failuresOf = (id) => {
    if (id === "p23-broken-a") throw new Error("a");
    if (id === "p23-broken-b") throw new Error("b");
    return {
      info: { family: id },
      decide: async () => ({ answers: [], truncated: false, length: 0 }),
    };
  };
  for (const id of ["p23-broken-a", "p23-broken-b", "p23-working-a", "p23-working-b"]) {
    registerDecisionFamily(id, {
      create: async () => failuresOf(id),
    });
  }
  const ids = ["p23-broken-a", "p23-broken-b", "p23-working-a", "p23-working-b"];

  await fc.assert(
    fc.asyncProperty(fc.array(fc.integer({ min: 0, max: 3 }), { minLength: 1, maxLength: 5 }), async (indices) => {
      const order = indices.map((index) => ids[index]);
      const firstWorking = order.findIndex((id) => id.startsWith("p23-working"));
      const reported = [];
      const attempt = createDecisionRuntime({
        family: order[0],
        fallback: order.slice(1),
        onFallback: (entry) => reported.push(entry.family),
      });
      if (firstWorking === -1) {
        await assert.rejects(attempt, (error) => error.message === "a" || error.message === "b");
        assert.deepEqual(reported, order);
      } else {
        const runtime = await attempt;
        assert.equal(runtime.info.family, order[firstWorking]);
        assert.deepEqual(reported, order.slice(0, firstWorking));
      }
    }),
    RUNS,
  );

  const failures = [];
  const runtime = await createDecisionRuntime({
    family: "p23-broken-a",
    fallback: ["p23-missing", "p23-working-a"],
    onFallback: (entry) => failures.push(`${entry.family}:${entry.error.message}`),
  });
  assert.equal(runtime.info.family, "p23-working-a");
  assert.deepEqual(failures, [
    "p23-broken-a:a",
    'p23-missing:unknown decision family "p23-missing"',
  ]);
});

test("[P-24] registration rejects a descriptor without a create function", () => {
  fc.assert(
    fc.property(fc.string({ minLength: 1, maxLength: 12 }), (id) => {
      assert.throws(() => registerDecisionFamily(id, {}), /descriptor\.create is required/);
      assert.throws(() => registerDecisionFamily(id, null), /descriptor\.create is required/);
    }),
    RUNS,
  );
  assert.throws(() => registerDecisionFamily("", { create() {} }), /id is required/);
});
