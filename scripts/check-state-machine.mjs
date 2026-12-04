import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

import { listFiles } from "./check-invariants.mjs";

export function parseMachine(text) {
  const payload = JSON.parse(text.replace(/^\uFEFF/, ""));
  const machine = payload ?? {};
  if (typeof machine.name !== "string" || machine.name.trim() === "") {
    throw new TypeError("machine.name must be a non-empty string");
  }
  if (typeof machine.initial !== "string") throw new TypeError("machine.initial must be a state");
  const states = machine.states;
  if (states === null || typeof states !== "object" || Array.isArray(states)) {
    throw new TypeError("machine.states must be an object");
  }
  const terminal = machine.terminal ?? [];
  if (!Array.isArray(terminal)) throw new TypeError("machine.terminal must be an array");
  for (const state of terminal) {
    if (!(state in states)) throw new TypeError(`terminal state ${state} is not declared in states`);
  }
  const events = machine.events;
  if (!Array.isArray(events) || events.length === 0) {
    throw new TypeError("machine.events must be a non-empty array");
  }
  const transitions = machine.transitions;
  if (!Array.isArray(transitions) || transitions.length === 0) {
    throw new TypeError("machine.transitions must be a non-empty array");
  }
  if (!(machine.initial in states)) {
    throw new TypeError(`initial state ${machine.initial} is not declared in states`);
  }
  const parsed = [];
  for (const [index, transition] of transitions.entries()) {
    if (!Array.isArray(transition) || transition.length < 3 || transition.length > 4) {
      throw new TypeError(`transitions[${index}] must be [from, event, to] or [from, event, to, guard]`);
    }
    const [from, event, to, guard = null] = transition;
    if (from !== "*" && !(from in states)) {
      throw new TypeError(`transitions[${index}]: unknown source state ${from}`);
    }
    if (!events.includes(event)) {
      throw new TypeError(`transitions[${index}]: unknown event ${event}`);
    }
    if (to !== null && !(to in states)) {
      throw new TypeError(`transitions[${index}]: unknown target state ${to}`);
    }
    if (guard !== null && (typeof guard !== "string" || guard.trim() === "")) {
      throw new TypeError(`transitions[${index}]: guard must be a non-empty string`);
    }
    parsed.push({ from, event, to, guard });
  }
  return {
    name: machine.name,
    initial: machine.initial,
    states: Object.keys(states),
    terminal,
    events,
    transitions: parsed,
    driver: typeof machine.driver === "string" ? machine.driver : null,
    code: machine.code ?? null,
  };
}

export function staticFailures(machine) {
  const failures = [];
  const terminal = new Set(machine.terminal);

  for (const transition of machine.transitions) {
    if (transition.from !== "*" && terminal.has(transition.from)) {
      failures.push(
        `${machine.name}: ${transition.from} is terminal but has an outgoing ${transition.event} transition`,
      );
    }
  }

  const bySource = new Map();
  for (const transition of machine.transitions) {
    const key = `${transition.from}\u0000${transition.event}`;
    const guarded = transition.guard !== null;
    const existing = bySource.get(key);
    if (existing === undefined) {
      bySource.set(key, transition);
      continue;
    }
    if (existing.guard === null && guarded) {
      bySource.set(key, transition);
      continue;
    }
    if (existing.guard !== null && guarded) continue;
    if (existing.guard !== null && !guarded) continue;
    failures.push(
      `${machine.name}: ${transition.from} --${transition.event}--> is not a function ` +
        `(${existing.to} and ${transition.to} with no guard to tell them apart)`,
    );
  }

  const reachable = new Set([machine.initial]);
  const frontier = [machine.initial];
  while (frontier.length > 0) {
    const current = frontier.pop();
    for (const transition of machine.transitions) {
      const applies = transition.from === current || transition.from === "*";
      if (!applies || transition.to === null || reachable.has(transition.to)) continue;
      reachable.add(transition.to);
      frontier.push(transition.to);
    }
  }
  for (const state of machine.states) {
    if (!reachable.has(state)) failures.push(`${machine.name}: state ${state} is unreachable from ${machine.initial}`);
  }

  for (const event of machine.events) {
    if (!machine.transitions.some((transition) => transition.event === event)) {
      failures.push(`${machine.name}: event ${event} has no transition anywhere`);
    }
  }

  if (machine.terminal.length === 0 && machine.states.length > 1 && machine.code === null) {
    const sinks = machine.states.filter(
      (state) => !machine.transitions.some((transition) => transition.from === state && transition.to !== null),
    );
    if (sinks.length === 0) {
      failures.push(`${machine.name}: no terminal state is declared and no state is a sink`);
    }
  }

  return failures;
}

export function codeFailures(machine, root) {
  const failures = [];
  if (machine.code === null) return failures;
  for (const [label, check] of Object.entries(machine.code)) {
    if (typeof check?.pattern !== "string" || !Array.isArray(check?.paths)) {
      failures.push(`${machine.name}: code.${label} needs paths and a pattern`);
      continue;
    }
    const files = listFiles(root, check.paths);
    if (files.length === 0) {
      failures.push(`${machine.name}: code.${label} matched no files`);
      continue;
    }
    const regex = new RegExp(check.pattern);
    const found = files.some((file) => regex.test(readFileSync(join(root, file), "utf8")));
    if (!found) {
      failures.push(`${machine.name}: code.${label} pattern ${check.pattern} does not appear in ${check.paths.join(", ")}`);
    }
  }
  return failures;
}

export function legal(machine, from, event, to) {
  return machine.transitions.some(
    (transition) =>
      (transition.from === from || transition.from === "*") &&
      transition.event === event &&
      transition.to === to,
  );
}

export function traceFailures(machine, trace) {
  const failures = [];
  let state = machine.initial;
  for (const step of trace) {
    const matches = machine.transitions.filter(
      (transition) =>
        (transition.from === state || transition.from === "*") && transition.event === step.event,
    );
    if (matches.length === 0) {
      failures.push(`${machine.name}: event ${step.event} is illegal in state ${state}`);
      return failures;
    }
    const chosen =
      step.to === undefined
        ? matches[0]
        : matches.find((transition) => transition.to === step.to) ?? null;
    if (chosen === null) {
      failures.push(
        `${machine.name}: from ${state}, ${step.event} cannot lead to ${String(step.to)} ` +
          `(legal: ${matches.map((transition) => String(transition.to)).join(", ")})`,
      );
      return failures;
    }
    state = chosen.to ?? state;
  }
  return failures;
}

async function main() {
  const root = process.cwd();
  const specPath = join(root, "spec", "state-machine.json");
  if (!existsSync(specPath)) {
    console.error("error: spec/state-machine.json is missing");
    return 1;
  }
  let machine;
  try {
    machine = parseMachine(readFileSync(specPath, "utf8"));
  } catch (error) {
    console.error(`error: cannot parse spec/state-machine.json: ${error.message}`);
    return 1;
  }

  const failures = [...staticFailures(machine), ...codeFailures(machine, root)];

  if (machine.driver !== null) {
    if (!existsSync(join(root, machine.driver))) {
      failures.push(`${machine.name}: driver ${machine.driver} does not exist`);
    } else {
      try {
        const driver = await import(pathToFileURL(join(root, machine.driver)).href);
        const trace = await driver.trace();
        if (!Array.isArray(trace) || trace.length === 0) {
          failures.push(`${machine.name}: driver returned no transitions to check`);
        } else {
          failures.push(...traceFailures(machine, trace));
          console.log(`${machine.name}: driver observed ${trace.length} transition(s)`);
        }
      } catch (error) {
        failures.push(`${machine.name}: driver failed (${error.message})`);
      }
    }
  }

  if (failures.length > 0) {
    for (const failure of failures) console.error(`error: ${failure}`);
    return 1;
  }
  console.log(
    `${machine.name}: ${machine.states.length} states, ${machine.events.length} events, ` +
      `${machine.transitions.length} transitions hold`,
  );
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = await main();
}
