# StartLux-Decision 0.8B — browser family notes

## Model and licence

- Pinned checkpoint: `QCTech/StartLux-Decision-v1.1-0.8B-Instant-ONNX` at
  `af15425c4957e88351f6cb98e12af6b7f6daa28f`. This is an **unofficial ONNX
  conversion**; the upstream model is
  `startlux-models/StartLux-Decision-v1.1-0.8B-Instant`.
- Licence of the upstream weights: **CC-BY-NC-4.0** (non-commercial use only).
  Shipping or running the q4 weights in a product must respect that licence.
- Default graph `onnx/model_q4.onnx` (640,608 B) plus its external-data
  sibling `onnx/model_q4.onnx_data` (565,903,360 B). The fetch layer already
  probes `.onnx.data` and `.onnx_data`, and the decider passes the sibling as
  `externalData: [{ path: "model_q4.onnx_data", data }]`.
- Alternates not used by default: `onnx/model_q4f16.onnx` (WebGPU-only) and
  `onnx/model_fp16.onnx`.

## Graph contract (verified)

- Input `input_ids` int64 `[batch, seq]`; output `letter_logits` float32
  `[batch, 26]` for letters A..Z.
- No attention mask: full-attention layers read bidirectionally while the
  linear-attention layers stay causal. There is no padding support, so every
  forward pass runs exactly one row and every row of a batch would have to be
  the same length. `decide()` therefore issues one forward per rendered
  prompt (and, for a wide choice, one per knockout round).
- `decision_config.json`: letter ids 32..57 for A..Z; temperatures
  `{noul: 1.0411, choice: 1.4364, score: 1.4021}`;
  `max_options_per_pass: 26`; `wide_choice {group: 25, keep: 3,
  residual: 0.001}`; `prompt_attention: "bidirectional"`.
- `config.json` `text_config.max_position_embeddings` is 262144. The decider
  reads it through the same cached JSON fetch as the decision config, and
  caps it with the caller's `maxLen` option when one is supplied. A prompt over
  the effective window throws `RangeError`; nothing is truncated, so
  `truncated` is always `false`.

## Protocol provenance

Mirrored from two references, with no invented formatting:

1. `QCTech/StartLux-Decision-0.8B-Demo` Space, file `startlux.js`:
   `ANNOTATE_MIN = 8`, `pyJson` spacing, `stateText`, `valueText`,
   `optionLines` (bare-id hiding and the yes/no naming), the Qwen3.5 chat
   template with thinking off (`<think>\n\n</think>\n\n`), the letter
   read-out, `choiceConfidence`, `scoreConfidence`, `answer`.
2. `github.com/StartLuxLabs/StartLux-Decision` at `main`
   (`startlux_decide/prompt.py`, `readout.py`, `pipeline.py`): choice lists
   over 26 options use `knockout_groups` / `knockout_finalists` /
   `knockout_combine` with the config's group/keep/residual.

The generator renders every fixture prompt with both the local
`buildStartLuxPrompt` and the reference JS port and fails if the bytes differ.
It also compares decoded answers and probabilities against the reference
functions before writing the fixture.

`noul` slot convention: the reference row is `[true, false]`, rendered
`A) yes`, `B) no`, and the answer is `p(true)` — the second slot of the
caller's usual `["no", "yes"]` option list. `startLuxAnswers` reports that as
`noul` and keys probabilities by the caller's two labels.

## Wide choice

For a choice with more than `max_options_per_pass` (26) options:

- options are split into near-equal consecutive groups of at most 25
  (`knockout_groups`);
- each group prompt is read at the `choice` temperature;
- the best 3 of each group (in group order) become finalists, capped at 26
  overall (`knockout_finalists`);
- one final prompt is read over the finalists, and the finalists share
  `1 - residual` of the probability while the knocked-out options share
  `residual` in proportion to their first-round probability
  (`knockout_combine`).

The result is a full distribution in the caller's original option order.
`decide()` returns every forward prompt in `prompts` (group prompts then the
final prompt) and `length` counts all of their tokens.

## Files

- `src/startlux/constants.mjs` — pins, letters, temperatures, wide defaults
- `src/startlux/protocol.mjs` — state/option rendering, chat template, softmax,
  knockout grouping, answer decoding
- `src/startlux/decider.mjs` — runtime, config loading, forward passes,
  RangeError, serial queue, disposal
- `src/startlux.mjs` — the family's public exports
- `test/startlux.test.mjs` — offline replay of the recorded fixture
- `test/fixtures/startlux-protocol.json` — tokenizer pieces, ids, prompts,
  real q4 `letter_logits`, probabilities and answers
- `export/startlux/make_js_fixtures.mjs` — the only networked generator

## Regenerating fixtures

```bash
node export/startlux/make_js_fixtures.mjs
```

The generator downloads the tokenizer, `decision_config.json`, `config.json`,
`onnx/model_q4.onnx` and `onnx/model_q4.onnx_data` into
`export/startlux/.cache/` (delete that directory afterwards; the graph weights
are not committed), loads the graph with onnxruntime-web in Node
(`ort.env.wasm.numThreads = 1`, wasm paths from `node_modules`), and writes
`test/fixtures/startlux-protocol.json`. It also downloads the reference
`startlux.js` into the OS temporary directory for the prompt comparison.

Cases: choice with 3 options, a yes/no question, a 5-level score, a
30-option wide choice (two group rounds plus a final round), a Chinese
choice prompt, and an over-long prompt that must throw `RangeError`.

## Recorded reference outputs

These are the answers in `test/fixtures/startlux-protocol.json`, computed from
the real q4 wasm `letter_logits` with the reference JS/Python read-out:

| case | result |
|---|---|
| choice-3 | `billing`, p = 0.9415, confidence 0.9123 |
| noul | p(yes) = 0.9351 |
| score-5 | expected level 2.7596, most likely `Immediately` (p = 0.5416) |
| wide-choice (30 options) | `support`, p = 0.2938; two 15-option groups, 6 finalists, residual 0.001 |
| chinese | `账单`, p = 0.7957 |
| overlong | 731 tokens at `maxLen: 128` → `RangeError`, no session run |

## Verification

```bash
node --test test/startlux.test.mjs
node node_modules/eslint/bin/eslint.js src/startlux src/startlux.mjs test/startlux.test.mjs --max-warnings 0
node node_modules/c8/bin/c8.js --reporter=text --include="src/startlux/**" --include="src/startlux.mjs" node --test test/startlux.test.mjs
```

The suite passes 37 tests offline. c8 reports 100% statements/lines/functions
and 99.64% branches; the only uncovered branch is the default
`transformers ?? await import("@huggingface/transformers")` path, which would
need a network tokenizer download and is therefore always injected in tests.

## Open points

- Only the q4 wasm path is covered by fixtures. `model_q4f16.onnx` is
  documented as WebGPU-only and `model_fp16.onnx` is untested here; both are
  exposed as constants for callers.
- The Node generator never exercises the WebGPU execution provider. The
  decider's webgpu → wasm retry is covered with fakes only.
- The ONNX conversion is unofficial and the weights are CC-BY-NC-4.0; this
  package only carries the runtime, not the weights.
- `truncated` is always false by design: an over-long prompt is an error, not
  a shortened prompt.
