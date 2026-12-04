import { test } from "node:test";
import assert from "node:assert/strict";

import { legal, parseMachine, staticFailures, traceFailures } from "./check-state-machine.mjs";

const machine = (overrides = {}) =>
  JSON.stringify({
    name: "sample",
    initial: "idle",
    terminal: ["done"],
    states: { idle: "start", busy: "working", done: "finished" },
    events: ["start", "finish", "dispose"],
    transitions: [
      ["idle", "start", "busy"],
      ["busy", "finish", "done"],
      ["*", "dispose", "done"],
    ],
    ...overrides,
  });

test("a well-formed machine parses", () => {
  const parsed = parseMachine(machine());
  assert.equal(parsed.name, "sample");
  assert.deepEqual(parsed.terminal, ["done"]);
  assert.equal(parsed.transitions.length, 3);
  assert.equal(parsed.transitions[0].guard, null);
});

test("parseMachine rejects malformed machines", () => {
  assert.throws(() => parseMachine(machine({ name: "" })), /machine\.name/);
  assert.throws(() => parseMachine(machine({ initial: "nowhere" })), /not declared in states/);
  assert.throws(() => parseMachine(machine({ terminal: ["ghost"] })), /terminal state ghost/);
  assert.throws(() => parseMachine(machine({ transitions: [] })), /non-empty array/);
  assert.throws(
    () => parseMachine(machine({ transitions: [["idle", "explode", "busy"]] })),
    /unknown event explode/,
  );
  assert.throws(
    () => parseMachine(machine({ transitions: [["nowhere", "start", "busy"]] })),
    /unknown source state/,
  );
  assert.throws(
    () => parseMachine(machine({ transitions: [["idle", "start", "nowhere"]] })),
    /unknown target state/,
  );
});

test("parseMachine accepts guarded transitions and rejects empty guards", () => {
  const parsed = parseMachine(machine({ transitions: [["idle", "start", "busy", "queue empty"]] }));
  assert.equal(parsed.transitions[0].guard, "queue empty");
  assert.throws(() => parseMachine(machine({ transitions: [["idle", "start", "busy", " "]] })), /guard must be/);
});

test("a valid machine has no static failures", () => {
  assert.deepEqual(staticFailures(parseMachine(machine())), []);
});

test("a terminal state with an outgoing transition fails", () => {
  const parsed = parseMachine(
    machine({
      events: ["start", "finish"],
      transitions: [
        ["idle", "start", "busy"],
        ["busy", "finish", "done"],
        ["done", "start", "busy"],
      ],
    }),
  );
  assert.match(staticFailures(parsed).join("\n"), /done is terminal but has an outgoing start transition/);
});

test("two targets for one unguarded event fail, guarded ones pass", () => {
  const ambiguous = parseMachine(
    machine({
      transitions: [
        ["idle", "start", "busy"],
        ["idle", "start", "done"],
      ],
    }),
  );
  assert.match(staticFailures(ambiguous).join("\n"), /is not a function/);

  const guarded = parseMachine(
    machine({
      events: ["start"],
      transitions: [
        ["idle", "start", "busy", "work remains"],
        ["idle", "start", "done", "work empty"],
      ],
    }),
  );
  assert.deepEqual(staticFailures(guarded), []);
});

test("an unreachable state fails", () => {
  const parsed = parseMachine(
    machine({
      states: { idle: "start", busy: "working", done: "finished", orphan: "never entered" },
    }),
  );
  assert.match(staticFailures(parsed).join("\n"), /state orphan is unreachable/);
});

test("an event with no transition anywhere fails", () => {
  const parsed = parseMachine(machine({ events: ["start", "finish", "dispose", "teleport"] }));
  assert.match(staticFailures(parsed).join("\n"), /event teleport has no transition/);
});

test("a trace is checked step by step", () => {
  const parsed = parseMachine(machine());
  assert.deepEqual(
    traceFailures(parsed, [
      { event: "start", to: "busy" },
      { event: "finish", to: "done" },
    ]),
    [],
  );
  assert.match(
    traceFailures(parsed, [{ event: "finish", to: "done" }]).join("\n"),
    /event finish is illegal in state idle/,
  );
  assert.match(
    traceFailures(parsed, [{ event: "start", to: "done" }]).join("\n"),
    /cannot lead to done/,
  );
});

test("a wildcard transition applies from every state", () => {
  const parsed = parseMachine(machine());
  assert.ok(legal(parsed, "busy", "dispose", "done"));
  assert.ok(legal(parsed, "idle", "dispose", "done"));
  assert.ok(!legal(parsed, "idle", "finish", "done"));
});
