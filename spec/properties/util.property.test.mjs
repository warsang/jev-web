import { test } from "node:test";
import assert from "node:assert/strict";
import { setTimeout as delay } from "node:timers/promises";
import fc from "fast-check";

import { hfUrl, argmax, createSerialQueue } from "../../src/util.mjs";
import { resolveDevice, resolveDtype } from "../../src/config.mjs";

const NUM_RUNS = Number(process.env.FAST_CHECK_NUM_RUNS ?? 100);
const RUNS = { numRuns: NUM_RUNS };

const model = fc.stringMatching(/^[a-z0-9-]+\/[a-z0-9.-]+$/);
const revision = fc.stringMatching(/^[a-f0-9]{0,40}$/);
const part = fc.oneof(fc.constant(""), fc.stringMatching(/^[a-zA-Z0-9._-]+$/));
const parts = fc.array(part, { maxLength: 4 });

test("[P-17] hfUrl drops empty path parts and includes a revision only when set", () => {
  fc.assert(
    fc.property(model, revision, parts, (repo, rev, pathParts) => {
      const url = hfUrl(repo, rev, ...pathParts);
      const kept = pathParts.filter(Boolean).join("/");
      const expectedPrefix = `https://huggingface.co/${repo}/resolve/${rev ? `${rev}/` : ""}`;
      assert.ok(url.startsWith(expectedPrefix), `${url} must start with ${expectedPrefix}`);
      assert.ok(url.endsWith(kept), `${url} must end with ${kept}`);
      assert.ok(!url.slice("https://".length).includes("//"), "no empty path segment");
      assert.equal(new URL(url).origin, "https://huggingface.co");
    }),
    RUNS,
  );
});

test("[P-18] argmax returns the first maximum or -1 for an empty input", () => {
  fc.assert(
    fc.property(fc.array(fc.double({ min: -100, max: 100, noNaN: true, noDefaultInfinity: true }), { maxLength: 30 }), (values) => {
      const index = argmax(values);
      if (values.length === 0) {
        assert.equal(index, -1);
        return;
      }
      assert.ok(index >= 0 && index < values.length);
      assert.equal(values[index], Math.max(...values));
      assert.equal(index, values.indexOf(Math.max(...values)));
    }),
    RUNS,
  );
});

test("[P-19] the serial queue never overlaps tasks and preserves submission order", async () => {
  for (const delays of fc.sample(fc.array(fc.integer({ min: 0, max: 5 }), { maxLength: 6 }), NUM_RUNS)) {
    const queue = createSerialQueue();
    let active = 0;
    let peak = 0;
    const completed = [];
    const results = await Promise.all(
      delays.map((milliseconds, index) =>
        queue(async () => {
          active += 1;
          peak = Math.max(peak, active);
          await delay(milliseconds);
          completed.push(index);
          active -= 1;
          return index;
        }),
      ),
    );
    assert.ok(peak <= 1);
    if (delays.length > 0) assert.equal(peak, 1);
    assert.deepEqual(completed, delays.map((_, index) => index));
    assert.deepEqual(results, delays.map((_, index) => index));
  }
});

test("[P-20] a rejected task does not wedge the serial queue", async () => {
  for (const failures of fc.sample(fc.array(fc.boolean(), { minLength: 1, maxLength: 6 }), NUM_RUNS)) {
    const queue = createSerialQueue();
    const settled = await Promise.all(
      failures.map((shouldFail, index) =>
        queue(async () => {
          if (shouldFail) throw new Error(`failure-${index}`);
          return index;
        }).then(
          (value) => ({ ok: true, value }),
          (error) => ({ ok: false, error }),
        ),
      ),
    );
    settled.forEach((result, index) => {
      if (failures[index]) {
        assert.equal(result.ok, false);
        assert.match(result.error.message, new RegExp(`failure-${index}`));
      } else {
        assert.deepEqual(result, { ok: true, value: index });
      }
    });
    await queue.idle();
    assert.equal(await queue(async () => "after"), "after");
  }
});

test("[P-21] device and dtype resolution follow the backend default", () => {
  fc.assert(
    fc.property(fc.constantFrom("auto", "webgpu", "wasm", "cpu"), fc.boolean(), (device, webgpu) => {
      const resolved = resolveDevice({ device, webgpu });
      assert.equal(resolved, device === "auto" ? (webgpu ? "webgpu" : "wasm") : device);
      assert.equal(resolveDtype(resolved, "auto"), resolved === "webgpu" ? "q4f16" : "q4");
    }),
    RUNS,
  );
  fc.assert(
    fc.property(
      fc.constantFrom("auto", "webgpu", "wasm"),
      fc.constantFrom("fp32", "fp16", "q8", "q4"),
      (device, dtype) => {
        assert.equal(resolveDtype(device, dtype), dtype);
      },
    ),
    RUNS,
  );
});
