# Assurance metrics

Measured at `2026-12-10` on commit `11a9c50`. The score is line coverage with a floor of 80; branches, functions and statements hold the same floor. Code health is desloppify's objective score, measured by the `code health` job with a floor of 80. Both are ratchets: a merge may raise a floor, never lower it.

How the score is built: [assurance.md](assurance.md).

## Layers

| Layer | Score | Floor | Status |
|---|---:|---:|---|
| Coverage (lines) | 97.05% | 93% | ok |
| Coverage (branches) | 89.28% | 81% | ok |
| Coverage (functions) | 96.74% | 94% | ok |
| Coverage (statements) | 97.05% | 93% | ok |
| Code health (jev-web) | 91.8 | 89 | ok |
| Formal properties | 24 | 24 | ok |
| Runtime monitors | 5 | 5 | ok |
| Fuzz targets | 4 | 4 | ok |
| Test files | 33 | 33 | ok |
| Invariant rules | 7 | 7 | ok |
| API contract | 1 entrypoints | 292 exports | ok |
| State machine (decision-queue) | 2 states | 5 transitions | ok |
| Ontology: decision families | 15/15 (100.0%) | 100% share | ok |
| Ontology: question kinds | 3/3 (100.0%) | 100% share | ok |
| Ontology: answer kinds | 3/3 (100.0%) | 100% share | ok |
| Ontology: artifact formats | 4/4 (100.0%) | 100% share | ok |
| Ontology: model variants | 2/2 (100.0%) | 100% share | ok |
| Lint | zero warnings | | |

## Policy

Line, branch, function and statement coverage each keep a floor in `infra/ci/coverage-baseline.json`, and no metric may fall below 80 whatever a stale floor says. The desloppify objective score keeps a floor in `infra/ci/desloppify-baseline.json` with the same 80-point minimum. The formal property and runtime monitor manifests pin each id, statement and module, so a property cannot be deleted, renamed or skipped quietly. `infra/ci/assurance-baseline.json` keeps the inventory floors for properties, monitors, fuzz targets and test files.

Regenerate with `npm run coverage && npm run assurance:readme`.
