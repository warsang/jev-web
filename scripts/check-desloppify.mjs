import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

export const MINIMUM_SCORE = 80;
const LANGUAGES = new Set(["javascript", "python"]);

export function effectiveFloor(recorded, minimum = MINIMUM_SCORE) {
  if (!Number.isFinite(recorded)) {
    throw new TypeError(`floor must be a finite number, got ${String(recorded)}`);
  }
  return Math.max(recorded, minimum);
}

function payloadOf(text) {
  const payload = JSON.parse(text.replace(/^\uFEFF/, ""));
  if (payload === null || typeof payload !== "object" || Array.isArray(payload)) {
    throw new TypeError("baseline must be a JSON object");
  }
  return payload;
}

export function parseBaseline(text) {
  const payload = payloadOf(text);
  const programs = new Map();
  const recorded = payload.programs;
  if (recorded === null || typeof recorded !== "object" || Array.isArray(recorded)) {
    throw new TypeError("programs must be a JSON object");
  }
  for (const [name, entry] of Object.entries(recorded)) {
    if (entry === null || typeof entry !== "object" || Array.isArray(entry)) {
      throw new TypeError(`${name}: program entry must be an object`);
    }
    if (typeof entry.path !== "string" || entry.path.trim() === "") {
      throw new TypeError(`${name}: path must be a non-empty string`);
    }
    if (!LANGUAGES.has(entry.language)) {
      throw new TypeError(`${name}: language must be one of ${[...LANGUAGES].join(", ")}`);
    }
    const floor = Number(entry.floor);
    effectiveFloor(floor);
    const dimensions = new Map();
    if (entry.dimensions !== undefined) {
      if (entry.dimensions === null || typeof entry.dimensions !== "object" || Array.isArray(entry.dimensions)) {
        throw new TypeError(`${name}: dimensions must be an object`);
      }
      for (const [dimension, recorded] of Object.entries(entry.dimensions)) {
        const dimensionFloor = Number(recorded);
        if (!Number.isFinite(dimensionFloor)) {
          throw new TypeError(`${name}: dimension ${dimension} floor must be a finite number`);
        }
        dimensions.set(dimension, dimensionFloor);
      }
    }
    programs.set(name, { path: entry.path, language: entry.language, floor, dimensions });
  }
  const exemptions = new Map();
  const exempt = payload._exemptions;
  if (exempt !== undefined) {
    if (exempt === null || typeof exempt !== "object" || Array.isArray(exempt)) {
      throw new TypeError("_exemptions must be a JSON object");
    }
    for (const [name, entry] of Object.entries(exempt)) {
      if (entry === null || typeof entry !== "object" || Array.isArray(entry)) {
        throw new TypeError(`${name}: exemption must be an object with a reason`);
      }
      if (typeof entry.reason !== "string" || entry.reason.trim() === "") {
        throw new TypeError(`${name}: exemption needs a non-empty reason`);
      }
      exemptions.set(name, entry);
    }
  }
  return { programs, exemptions };
}

export function evaluateScores(results, { minimum = MINIMUM_SCORE, enforceDimensions = false } = {}) {
  const failures = [];
  for (const { program, score, floor, dimensions = new Map(), dimensionFloors = new Map() } of results) {
    const effective = effectiveFloor(floor, minimum);
    if (!Number.isFinite(score)) {
      failures.push(`${program}: no numeric objective score`);
    } else if (score < effective) {
      const rule =
        effective > floor
          ? `below the ${minimum}-point minimum (recorded floor ${floor})`
          : "below the recorded floor";
      failures.push(
        `${program}: objective score ${score.toFixed(1)} is ${rule}; this change lowers ` +
          "the code-health baseline. Fix what the change added, or re-baseline deliberately " +
          "in the same commit.",
      );
    }
    if (!enforceDimensions) continue;
    for (const [dimension, dimensionFloor] of dimensionFloors) {
      if (!dimensions.has(dimension)) continue;
      const actual = dimensions.get(dimension);
      if (actual < dimensionFloor) {
        failures.push(
          `${program}: ${dimension} score ${actual.toFixed(1)} is below its floor ` +
            `${dimensionFloor}; the dimension ratchet only moves up.`,
        );
      }
    }
  }
  return failures;
}

export function formatTable(results) {
  const pad = Math.max(7, ...results.map(({ program }) => program.length));
  const lines = [`${"program".padEnd(pad)}  objective  floor`];
  for (const { program, score, floor } of results) {
    const effective = effectiveFloor(floor);
    lines.push(
      `${program.padEnd(pad)}  ${score.toFixed(1).padStart(9)}  ${String(effective).padStart(5)}  ${
        score >= effective ? "ok" : "DROP"
      }`,
    );
  }
  const dimensionRows = results.flatMap(({ program, dimensions = new Map(), dimensionFloors = new Map() }) =>
    [...dimensionFloors].map(([dimension, floor]) => ({
      program,
      dimension,
      actual: dimensions.get(dimension),
      floor,
    })),
  );
  if (dimensionRows.length > 0) {
    const programPad = Math.max(7, ...dimensionRows.map(({ program }) => program.length));
    const dimensionPad = Math.max(9, ...dimensionRows.map(({ dimension }) => dimension.length));
    lines.push("");
    lines.push(`${"program".padEnd(programPad)}  ${"dimension".padEnd(dimensionPad)}  score  floor`);
    for (const { program, dimension, actual, floor } of dimensionRows) {
      const measured = Number.isFinite(actual) ? actual : null;
      lines.push(
        `${program.padEnd(programPad)}  ${dimension.padEnd(dimensionPad)}  ${
          measured === null ? "n/a  " : measured.toFixed(1).padStart(5)
        }  ${String(floor).padStart(5)}  ${
          measured === null ? "n/a" : measured >= floor ? "ok" : "DROP"
        }`,
      );
    }
  }
  return lines.join("\n");
}

function run(command, args, root) {
  const result = spawnSync(command, args, {
    cwd: root,
    encoding: "utf8",
    maxBuffer: 32 * 1024 * 1024,
  });
  if (result.error) throw new Error(result.error.message);
  if (result.status !== 0) {
    const detail = String(result.stderr ?? result.stdout ?? "").trim();
    throw new Error(`${command} ${args.join(" ")} exited ${String(result.status)}: ${detail}`);
  }
  return result.stdout;
}

function scoreOf(program, root) {
  const language = ["--lang", program.language];
  run("desloppify", [...language, "scan", "--path", program.path, "--profile", "ci", "--no-badge"], root);
  const status = run("desloppify", [...language, "status", "--json"], root);
  const parsed = JSON.parse(status);
  const score = Number(parsed.objective_score);
  const scans = Number(parsed.scan_count ?? 0);
  if (!Number.isFinite(score) || scans < 1) {
    throw new Error("no completed scan in state; refusing to score a stale snapshot");
  }
  const dimensions = new Map();
  for (const [name, value] of Object.entries(parsed.dimension_scores ?? {})) {
    if (!value || !(Number(value.checks) > 0)) continue;
    const measured = Number(value.score);
    if (Number.isFinite(measured)) dimensions.set(name, measured);
  }
  return { score, dimensions };
}

function main() {
  const root = process.cwd();
  const baselinePath = join(root, "infra", "ci", "desloppify-baseline.json");
  if (!existsSync(baselinePath)) {
    console.error(`error: missing baseline: ${relative(root, baselinePath)}`);
    return 1;
  }
  let baseline;
  try {
    baseline = parseBaseline(readFileSync(baselinePath, "utf8"));
  } catch (error) {
    console.error(`error: cannot parse ${relative(root, baselinePath)}: ${error.message}`);
    return 1;
  }
  const { programs, exemptions } = baseline;
  if (programs.size === 0) {
    console.error("error: the baseline declares no programs");
    return 1;
  }
  for (const [name, entry] of exemptions) {
    console.log(`code health: ${name} exempt (${entry.reason})`);
  }

  const errors = [];
  const results = [];
  for (const [name, program] of programs) {
    if (!existsSync(join(root, program.path))) {
      errors.push(`${name}: path ${program.path} does not exist`);
      continue;
    }
    try {
      const measured = scoreOf(program, root);
      results.push({
        program: name,
        score: measured.score,
        floor: program.floor,
        dimensions: measured.dimensions,
        dimensionFloors: program.dimensions,
      });
    } catch (error) {
      errors.push(`${name}: ${error.message}`);
    }
  }

  if (results.length > 0) console.log(formatTable(results));
  const enforceDimensions = process.env.DESLOPPIFY_CI === "1";
  if (!enforceDimensions && results.length > 0) {
    console.log("note: dimension floors are enforced on the Linux runner (DESLOPPIFY_CI=1)");
  }
  errors.push(...evaluateScores(results, { enforceDimensions }));
  if (errors.length > 0) {
    for (const error of errors) console.error(`error: ${error}`);
    return 1;
  }
  console.log(`code-health floors hold across ${results.length} programs (minimum ${MINIMUM_SCORE})`);
  return 0;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main();
}
