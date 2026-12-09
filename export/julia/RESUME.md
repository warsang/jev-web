# julia (Julia-1 marker readout) browser family — resume notes

Status: **implemented, fixture-backed, offline tests green.** The family runs
the pinned `SupersonicLabs/Julia-1-ONNX` graph through `onnxruntime-web` with a
lazy `@huggingface/transformers` tokenizer, mirrors the authoritative
`index.js` encoder, and replays real graph outputs in `test/julia.test.mjs`.

## Pinned checkpoint

| field | value |
|---|---|
| repo | `SupersonicLabs/Julia-1-ONNX` |
| revision | `82a2fadf8fccfccdc5fd4e1009ba8f1a265eb7a8` |
| graph | `model.onnx` (2,988,923 bytes) |
| weights | `model.onnx.data` (576,782,336 bytes), loaded through `fetchOnnxExternalData` |
| tokenizer | `tokenizer.json` (34,363,188 bytes), via `AutoTokenizer` |
| license | Apache-2.0 |
| architecture | WebGPU-first export of `SupersonicLabs/Julia-1` |

Graph I/O: `input_ids` int64 `[B,L]`, `attention_mask` int64 `[B,L]`,
`marker_pos` int64 `[B,K]`, `marker_mask` bool `[B,K]`, `qtype` int64 `[B]` ->
`logits` float32 `[B,K]`. The repository has no `config.json`, so `maxLen`
comes from the caller or the pinned 1024-token default.

## Layout

For one question, following `index.js` exactly:

```
[BOS] tokens("type question: " + question) [EOS]
[<mask>] tokens(" " + option_0) [<mask>] tokens(" " + option_1) ...
[EOS] tokens(state) [EOS]
```

`type` is `choice`, `score` or `noul`. The reserved tokenizer marker
(`<mask>`) is replaced by a single space in the question, every option and the
state. Strings pass through untouched (no trimming); other states become
`pythonJSON` output — insertion-order keys, `, ` / `: ` separators, nested
arrays and objects. `marker_pos` records the index of every option's marker,
and `marker_mask` is true for each real option slot.

Under the strict encoding the reference uses by default, nothing is truncated.
The family turns every one of those lossless limits into a `RangeError`:

- question option count outside 2–20 (noul is exactly 2);
- an option above 48 tokens;
- question + options above the 256-token lossless head budget;
- a state above the room left by the question, or a sequence that leaves no
  room at all.

`truncated` is therefore always `false`.

## Math

```
weights        = exp(logits - max(logits))
probabilities  = weights / sum(weights)
```

`choice` returns the winning caller label and its probability. `score`
returns `sum(p_i * i)` plus the winning level. `noul` returns `p(second slot)`
(no/yes by default) and the larger slot probability as confidence. Every
`answers[].probabilities` is this full raw distribution and `confidence` is
its top value.

`juliaDisplayProbabilities(values)` separately reproduces the reference
`displayProbabilities` UI transform: a winner above 0.95 with every other
value below 0.045 becomes one-hot, otherwise values below 0.01 are dropped and
the rest renormalised.

## Forward strategy

`decide` runs **one forward per question** with `B = 1`. The reference encoder
can pad a batch to a multiple of 8 with `attention_mask`, and
`bufferJuliaBatch` implements that packing, but Julia's batch invariance was
not measured, so the decider does not share rows across questions.

## Fixture provenance

`export/julia/make_js_fixtures.mjs` is the only network-using file. It
downloads the tokenizer, graph and external weights from the pinned revision,
runs `onnxruntime-web` in Node (`numThreads = 1`, wasm paths pointed at
`node_modules`, `externalData` for `model.onnx.data`) and records:

- the real tokenizer pieces for the question head, every option and the state;
- the laid-out `ids`, `marker_pos` and `marker_mask`;
- the real graph `logits` for each single-question forward;
- the final raw probabilities, the reference display transform, and the
  answers.

Before writing, the generator cross-checks the source encoder against an
independent transcription of `index.js` `serialize()` and checks the answers
against independent reference softmax/display math. Downloads are cached in
`%TEMP%/julia-1-fixtures` (override with `JULIA_CACHE`). Command:

```bash
node export/julia/make_js_fixtures.mjs
```

Cases: choice with 3 options + noul + score with 5 levels (one mixed case),
a unicode/object state, a 2-option edge, a 20-option edge, a 21-option
refusal, and an over-long state refusal (5601 state tokens against the 1024
window). The refusal cases store only the request and `expectedError`; no
graph call is made.

## Exports from `src/julia.mjs`

`createJuliaDecider`, `encodeJuliaQuestions`, `bufferJuliaBatch`,
`juliaAnswersFromLogits`, `juliaDisplayProbabilities`, `juliaOptionTexts`,
`renderJuliaContent`, `JULIA_DEFAULT_MODEL`, `JULIA_DEFAULT_REVISION`,
`JULIA_DEFAULT_FILE`, `JULIA_DEFAULTS`, `JULIA_QTYPE`, `JULIA_QTYPE_NAMES`,
`JULIA_MIN_OPTIONS`, `JULIA_MAX_OPTIONS`, `JULIA_MAX_LEN`.

`info` is `{ family: "julia", model, revision, device, maxLen }`.

## Verification

```bash
node --test test/julia.test.mjs
npx eslint src/julia src/julia.mjs test/julia.test.mjs --max-warnings 0
npx c8 --include="src/julia/*" --include="src/julia.mjs" node --test test/julia.test.mjs
```

Coverage: **100% statements, 100% branches, 100% functions, 100% lines** for
`src/julia/*` and `src/julia.mjs`.

## Example real outputs

`mixed-choice-noul-score` (single-question forwards):

- choice 3: `sales`, `p(sales)=0.9235103`, confidence `0.9235103`.
- noul: `p(yes)=0.05176238`, confidence `0.94823762`.
- score 5: `3.13818384`, level `critical`, confidence `0.52265641`
  (raw: `cosmetic=0.0095242`, `minor=0.01931327`, `moderate=0.31727344`,
  `serious=0.13123269`, `critical=0.52265641`).

`unicode-object-state`: `refund`, `p=0.99946526`.
`two-option-choice`: `no`, `p=0.95698637`.
`twenty-option-choice`: `queue-12`, `p=0.52955549`.

Calling `juliaDisplayProbabilities` on those raw distributions reproduces the
reference UI: `refund`/`no` become one-hot, and the score case drops
`cosmetic=0.0095242` before renormalising.

## Not done here

Registration in `src/index.mjs` / `src/registry.mjs`, type declarations,
README/demo wiring and package keywords are intentionally left to the parent
agent. No shared file outside `src/julia*`, `test/julia.test.mjs`,
`test/fixtures/julia-protocol.json` and `export/julia/` was changed.

Open item: the reference also exposes a non-strict mode that silently trims
the head/state. This family deliberately does not implement it: every
lossless limit raises `RangeError` as required.
