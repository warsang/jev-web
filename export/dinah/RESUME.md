# dinah (Dinah-1) browser family — resume notes

Status: **implemented, fixture-backed, offline tests green.** The family runs
the pinned Dinah-1 int8 ONNX graph through `onnxruntime-web` with a lazy
`@huggingface/transformers` tokenizer, mirrors the reference `dinah.py`
layout/math, and replays real graph outputs in `test/dinah.test.mjs`.

## Pinned checkpoint

| field | value |
|---|---|
| repo | `Lukitaduarte/dinah-1` |
| revision | `b518a5e773597a00b13cfdae928ca1fd65c208f1` |
| graph | `onnx/model_int8.onnx` (150,722,873 bytes) |
| alternate | `onnx/model_8bit.onnx` (164,506,332 bytes), selectable via `file` |
| license | Apache-2.0 |
| architecture | 150M ModernBERT encoder, `max_length` 8192, `pad_multiple` 64 |

The graph takes exactly `ids`, `pad_mask`, `opt_positions`, `opt_mask`,
`qtype` and returns `logits` `[B,n]` plus `conf_logit` `[B]`.

## Layout

For one question:

```
[CLS] tokens(render(instructions)) [SEP] tokens(render(state)) [SEP]
[OPT] tokens(render(option_0)) [OPT] tokens(render(option_1)) ...
```

`render()` strips strings, turns `null`/`undefined` into `""`, and emits
compact JSON with recursively sorted keys and unicode preserved for every
other value. `opt_positions` record the token index of each `[OPT]` marker.
Nothing is truncated: a request above `max_length` raises `RangeError`.
The batch is padded with `[PAD]` up to the next multiple of `pad_multiple`
with `pad_mask` 0 on padding and `opt_mask` 0 on unused option slots.

`noul` uses the two fixed contents `"The statement above is false."` and the
question instructions. `choice` and `score` render the caller's option labels.

## Math

```
z              = logits[q, 0..k-1] / temperature[qtype][min(max(k,2),9)-2]
probabilities  = softmax(z)
confidence     = sigmoid(clamp(0.7 * conf_logit - 0.1, -30, 30))
```

`choice` returns the argmax label and the calibrated confidence. `noul`
returns `p[yes]` and the calibrated confidence. `score` returns
`sum(p_i * i)`, the argmax level and the calibrated confidence.

## Fixture provenance

`export/dinah/make_js_fixtures.mjs` is the only network-using file. It
downloads `config.json`, the int8 graph and the tokenizer files from the
pinned revision, then runs `onnxruntime-web` in Node (`numThreads = 1`, wasm
paths pointed at the linked `node_modules`) to record:

- the real tokenizer piece ids for instructions, state and every option;
- the laid-out `ids` and `opt_positions`;
- the real graph `logits`/`conf_logit` for each single question and for the
  full batched case;
- the final probabilities, calibrated confidence and answers.

Command:

```bash
node export/dinah/make_js_fixtures.mjs
```

Downloads are cached in `%TEMP%/dinah-1-fixtures` on Windows (override with
`DINAH_CACHE`). The generator writes `test/fixtures/dinah-protocol.json`.

Cases: `choice` with 3 options, `noul`, `score` with 5 levels (all in one
mixed batch), a unicode/object state, and an over-long refusal (10021 real
tokens against the 8192 window). The over-long case stores the required
length and expects `RangeError`; no graph call is made.

### Batch note

The int8 graph is not exactly batch-invariant: a row's logits shift when
other rows share the batch (a fully padded neighbour changes row 0). The
reference `predict()` batches rows, so the runtime keeps `batchSize` and the
fixture stores both the real single-row outputs and the real batched outputs.
Tests replay each path against its own recorded outputs rather than asserting
single-row/batch equality.

## Exports from `src/dinah.mjs`

`createDinahDecider`, `renderDinahContent`, `encodeDinahQuestions`,
`packDinahBatch`, `dinahAnswersFromLogits`, `dinahTemperature`,
`dinahConfidence`, `DINAH_DEFAULT_MODEL`, `DINAH_DEFAULT_REVISION`,
`DINAH_DEFAULT_FILE`, `DINAH_ALT_FILE`, `DINAH_DEFAULTS`, `DINAH_QTYPE`,
`DINAH_QTYPE_NAMES`, `DINAH_NOUL_DESCRIPTIONS`, `DINAH_PLATT`,
`DINAH_TEMPERATURE`.

## Verification

```bash
node --test test/dinah.test.mjs
npx eslint src/dinah src/dinah.mjs test/dinah.test.mjs --max-warnings 0
npx c8 --include="src/dinah/*" --include="src/dinah.mjs" node --test test/dinah.test.mjs
```

Coverage: **100% statements, 100% branches, 100% functions, 100% lines** for
`src/dinah/*` and `src/dinah.mjs`.

## Example real outputs (`mixed-choice-noul-score`)

Single-row graph outputs:

- `choice`: `billing`, `p(billing)=0.98066827`, confidence `0.97269351`.
- `noul`: `p(yes)=0.78113727`, confidence `0.88591171`.
- `score`: `3.19872579`, level `serious`, confidence `0.93198055`.

The same three questions in one batch produce `sales` (0.38758997),
`p(yes)=0.86522108` and score `3.39918483`; see the batch note above.

## Not done here

Registration in `src/index.mjs` / `src/registry.mjs`, type declarations,
README/demo wiring and package keywords are intentionally left to the parent
agent. No shared file outside `src/dinah*`, `test/dinah.test.mjs`,
`test/fixtures/dinah-protocol.json` and `export/dinah/` was changed.
