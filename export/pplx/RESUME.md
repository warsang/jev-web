# pplx (PPLX Decider Flash v1.3) browser family — resume notes

Status: **implemented, fixture-backed, offline tests green.** The family runs
the pinned int4/FP32 ONNX graph through `onnxruntime-web` with a lazy
`@huggingface/transformers` tokenizer, mirrors the reference
`perplexity-ai/pplx-decider-flash-v1.3` protocol (`joint-chunked-readout-v1`,
version 4, separate mode), and replays real graph outputs in
`test/pplx.test.mjs`.

## Pinned checkpoint

| field | value |
|---|---|
| repo | `Ruurd/PPLX-Decider-Flash-v1.3-ONNX` |
| revision | `79e673ef521eef11d3bebeafe8b7a18027be3414` |
| graph | `model.onnx` (528,336 bytes) |
| weights | `model.fp32.data_000` (1,065,779,200), `_001` (1,073,152,000), `_002` (576,689,216) |
| tokenizer | `tokenizer.json` (19,989,339 bytes), Qwen2 BPE, 248,320 rows |
| license | Apache-2.0 (upstream `perplexity-ai/pplx-decider-flash-v1.3` @ `3df8d577c17facbdc995536bfb65785f1582a1e6`) |
| architecture | Qwen3.5-4B text backbone, 32 layers (24 linear-attention states, 8 full-attention), 255-row FP32 readout |

The graph takes `input_ids` int64 `[B,L]`, `position_ids` int64 `[3,B,L]`
and **48** state tensors — `past.N.conv` `[B,8192,3]` and
`past.N.recurrent` `[B,32,128,128]` for `N` = 0,1,2,4,5,6,8,9,10,12,13,14,
16,17,18,20,21,22,24,25,26,28,29,30. It returns `logits` f32 `[B,1,255]`
plus 48 `present.*` outputs that the runtime ignores.

The task brief said 40 state tensors; the shipped graph has 48 (24 conv + 24
recurrent). The fixture records the session's own input metadata and the test
asserts `PPLX_STATE_LAYERS` covers it exactly.

State is zeroed from `session.inputMetadata` (onnxruntime-web publishes `dims`,
onnxruntime-node publishes `shape`; both are accepted), with `batch_size` → 1,
`past_sequence_length` → 0, `kv_cache_dim` → 256. When metadata is absent
(tests) the pinned constants are used.

## Protocol (mirrors `pplx_decider/protocol.py` and `model.py`)

One sequence per question, batch 1, unpadded, fresh zero state:

```
context  = "<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n"
         + "<|im_start|>user\nState:\n" + text(state)
context += "<|fim_middle|>"                       (separator id 248061)
question  = "Question:\n" + instructions + "\nOptions:\n"
         + "A: …" lines (codes A..Z, AA.., 255 rows)
question += "<|fim_suffix|>"                      (marker id 248062)
ids       = tokenize(context) ++ tokenize(question)   (separately, as the reference does)
```

`text()` renders a string unchanged and every other value as Python
`json.dumps`-style JSON (`, ` / `: ` separators, unicode preserved, `NaN` for
non-finite numbers). The checkpoint's 20 `special` added tokens plus the
marker and separator are neutralised to full-width `＜` / `＞` brackets before
tokenization, exactly like `Encoder._text`; the non-special added tokens
(`<think>`, `<tool_call>`, `<|fim_prefix|>`, …) are left alone, as upstream
does.

`noul` options are `"No / false"` / `"Yes / true"` unless `criteria.false` /
`criteria.true` (or the `no` / `yes` aliases) describe them. `choice` shows
`label` or `label: description`; `score` shows the ordered level texts.

Read-out: `logits[0, 0, 0..k-1] / temperature`, softmax over the valid rows
only. `temperature = 1.3302962111834522` from `decision_config.json` /
`export-info.json`, applied once.

Answers (reference `protocol.answer()`):

- `choice`: argmax label; `confidence = (p[best] - 1/k) / (1 - 1/k)` clamped
  to `[0, 1]`.
- `noul`: `noul = p[slot 1]` (true).
- `score`: `score = Σ i·p[i]`, `legend` of the level texts,
  `confidence = 1 - Σ p[i]·|i-best| / (Σ|i-midpoint| / k)` clamped to `[0, 1]`.

Every answer carries the full `probabilities` map and a `confidence`; the
reference omits both on `noul`, and this family also adds `index` / `level`
to match the shared `Answer` contract. Nothing is truncated: a prompt above
`maxLen` (2048) raises `RangeError`; invalid graph output shapes raise too.

The model's own browser limit is 2048 tokens per field. The 2.74 GB pack
needs a real WebGPU browser; the wasm32 heap cannot hold it.

## Fixture provenance

`export/pplx/make_js_fixtures.mjs` is the only network-using file. It
downloads the graph, all three weight shards and the tokenizer from the
pinned revision into `%TEMP%/pplx-decider-onnx-79e673` (override with
`PPLX_CACHE`), verifies the SHA-256 of every downloaded graph file, opens the
session with `onnxruntime-node` (native CPU — `onnxruntime-web`'s wasm32 heap
is far too small for 2.7 GB), and records:

- the session's own input/output metadata and the resolved state dims;
- an independent reference rendering of the context/question/prompt, asserted
  equal to `buildPplxPrompt` before recording;
- the real tokenizer ids (context and question tokenized separately), the
  single-token marker/separator ids and their self-decode, and that
  `add_special_tokens` makes no difference;
- the three-section `position_ids` the runtime builds;
- the real 255 readout logits, the valid-row probabilities and the reference
  answers.

Command:

```bash
node export/pplx/make_js_fixtures.mjs
```

Cases: `choice3` (3 options), `noul`, `score4` (4 levels), `unicode-object`
(a JSON state with `Zoë`, an emoji and Japanese), `mixed` (choice + noul +
score over one state: three forwards, one per question) and an over-long
refusal (`220 ×` a sentence, 2932 real tokens against the 2048 window, no
forward).

Recorded pins (SHA-256): `model.onnx`
`de80f88d5877e2ccfd87de6e43581a82fb8283ba0ded984c0b7383a4c283946e`,
`model.fp32.data_000` `84294e1e…e50`, `_001` `6b8151b3…a9c`, `_002`
`d6445b63…8fe`.

## Exports from `src/pplx.mjs`

`createPplxDecider`, `renderPplxContent`, `buildPplxPrompt`, `pplxQuestionDef`,
`pplxCodeForIndex`, `pplxAnswersFromLogits`, `pplxStateInputs`,
`PPLX_DEFAULT_MODEL`, `PPLX_DEFAULT_REVISION`, `PPLX_DEFAULT_FILE`,
`PPLX_DEFAULTS`, `PPLX_CODES`, `PPLX_TEMPERATURE`, `PPLX_MAX_LEN`,
`PPLX_MARKER`, `PPLX_SEPARATOR`.

`info` = `{ family: "pplx", model, revision, file, device, maxLen,
temperature, configSource }`.

Options: `model`, `revision`, `file`, `ort`, `transformers`, `fetchImpl`,
`wasmPaths`, `device` (`auto`/`webgpu`/`wasm`), `sessionFactory`,
`onProgress`, `maxLen`, `scope`.

`joint_config.json` is validated against the pinned version 4 template,
marker and separator; `decision_config.json` is validated for
`format_version: 2`, `attention_mode: noncausal_full_attention` and the exact
255-code table. Anything else raises `TypeError` before weights are fetched.

## Verification

```bash
node --test test/pplx.test.mjs
npx eslint src/pplx src/pplx.mjs test/pplx.test.mjs --max-warnings 0
npx c8 --include="src/pplx/*" --include="src/pplx.mjs" node --test test/pplx.test.mjs
```

Coverage: **100% statements, 100% branches, 100% functions, 100% lines** for
`src/pplx/*` and `src/pplx.mjs`. The whole unit suite
(`node --test test/*.test.mjs`) stays green (408 tests).

## Real outputs

Recorded from the real int4 graph (CPU, `onnxruntime-node`):

| case | tokens | answer |
|---|---|---|
| `choice3` | 111 | `refund & dispute`, p = 0.99822718, confidence 0.99734077 |
| `noul` | 92 | p(yes) = 0.99707856 |
| `score4` | 105 | score 1.98443538, level 2 (`frustrated`), p = 0.61977971, confidence 0.58854882 |
| `unicode-object` | 120 | `billing`, p = 0.92256180, confidence 0.84512360 |
| `mixed` choice | 111 | `refund & dispute`, p = 0.99822718, confidence 0.99734077 |
| `mixed` noul | 96 | p(yes) = 0.99857231 (custom criteria wording) |
| `mixed` score | 95 | score 2.42785776, level 3 (`angry`), p = 0.50479955, confidence 0.42785776 |
| `overlong` | 2932 | refused, `RangeError`, no forward |

The mixed-state questions differ from the standalone ones only where the
prompt differs (the noul carries custom true/false descriptions, the score
question is asked over the calmer billing state).

## Not done here

Registration in `src/index.mjs` / `src/registry.mjs`, type declarations,
README/demo wiring and package keywords are intentionally left to the parent
agent. No shared file outside `src/pplx*`, `test/pplx.test.mjs`,
`test/fixtures/pplx-protocol.json` and `export/pplx/` was changed.
