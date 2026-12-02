#!/usr/bin/env node

import { execFileSync } from "node:child_process";
import process from "node:process";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const REQUIRED_CHECKS = [
  "static checks",
  "test",
  "coverage floors",
  "fuzz smoke",
  "formal properties",
  "code health",
  "mutation gate",
];

const GREEN = new Set(["SUCCESS", "NEUTRAL"]);

function stateOf(check) {
  if (check === null || check === undefined) return "missing";
  if (check.__typename === "StatusContext") return check.state ?? "UNKNOWN";
  if (check.status !== "COMPLETED") return check.status ?? "PENDING";
  return check.conclusion ?? "UNKNOWN";
}

function timestampOf(check) {
  const value = check.startedAt ?? check.createdAt ?? check.completedAt;
  if (typeof value !== "string") return 0;
  const parsed = Date.parse(value);
  return Number.isNaN(parsed) ? 0 : parsed;
}

export function latest(rollup, name) {
  const matches = rollup.filter((check) => (check.name ?? check.context) === name);
  if (matches.length === 0) return null;
  return matches.sort((left, right) => timestampOf(right) - timestampOf(left))[0];
}

export function latestInFamily(rollup, name) {
  const matches = rollup.filter((check) => {
    const actual = check.name ?? check.context ?? "";
    return actual === name || actual.startsWith(`${name} (`);
  });
  if (matches.length === 0) return null;
  return matches.sort((left, right) => timestampOf(right) - timestampOf(left))[0];
}

export function evaluatePullRequest(pr) {
  const lines = [];
  let ok = true;

  if (pr.state !== "OPEN") {
    ok = false;
    lines.push(`state: ${pr.state ?? "UNKNOWN"} (must be OPEN)`);
  }
  if (pr.mergeable !== "MERGEABLE") {
    ok = false;
    lines.push(`mergeable: ${pr.mergeable ?? "UNKNOWN"} (must be MERGEABLE)`);
  }

  const rollup = Array.isArray(pr.statusCheckRollup) ? pr.statusCheckRollup : [];
  if (rollup.length === 0) {
    ok = false;
    lines.push("checks: none reported (must all be green)");
  }

  for (const check of rollup) {
    const name = check.name ?? check.context ?? "check";
    const state = stateOf(check);
    const green = GREEN.has(state);
    if (!green) ok = false;
    lines.push(`${green ? "ok  " : "FAIL"} ${name}: ${state}`);
  }

  for (const name of REQUIRED_CHECKS) {
    const state = stateOf(latestInFamily(rollup, name));
    if (!GREEN.has(state)) {
      ok = false;
      lines.push(`FAIL required ${name}: ${state}`);
    }
  }

  return { ok, lines };
}

function fail(message) {
  console.error(`merge gate: ${message}`);
  process.exit(1);
}

function gh(args) {
  try {
    return execFileSync("gh", args, {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
  } catch (error) {
    const stderr = error?.stderr?.toString().trim();
    fail(stderr === "" || stderr === undefined ? String(error) : stderr);
  }
}

function main() {
  const prNumber = process.argv[2] ?? process.env.PR_NUMBER;
  const query = [
    "pr",
    "view",
    ...(prNumber === undefined ? [] : [prNumber]),
    "--json",
    "number,title,state,url,mergeable,statusCheckRollup",
  ];

  let pr;
  try {
    pr = JSON.parse(gh(query));
  } catch (error) {
    fail(`cannot read the pull request: ${error instanceof Error ? error.message : String(error)}`);
  }

  const result = evaluatePullRequest(pr);
  console.log(`PR #${pr.number}: ${pr.title}`);
  console.log(pr.url);
  for (const line of result.lines) console.log(`  ${line}`);

  if (!result.ok) fail("some checks are not green; do not merge");
  console.log("merge gate: all required checks are green");
}

if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
