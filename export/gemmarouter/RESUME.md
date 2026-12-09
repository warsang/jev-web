# gemma-router — browser export notes

Status: **implemented and fixture-verified offline.** The family is the
EmbeddingGemma 2 270M bi-encoder plus the set-equivariant decision head from
`Ajeet-001/embeddinggemma2-decision-router`. The JS runtime reproduces the
reference `decision_index_engine.py` rendering, sims, Null Gate math and
answer decoding against fixtures produced by the real int8 ONNX graphs.

| item | value |
|---|---|
| model | `Ajeet-001/embeddinggemma2-decision-router` |
| revision | `9809b3bc520b57f29e1c2e2df74f794708796337` |
| encoder (default) | `onnx/encoder_int8.onnx` — 273,428,173 bytes |
| head (default) | `onnx/decision_head_int8.onnx` — 11,749,523 bytes |
| encoder (fp32 alternate) | `onnx/encoder.onnx` — 1,085,360,579 bytes |
| head (fp32 alternate) | `onnx/decision_head.onnx` — 46,523,767 bytes |
| router config | `onnx/router_onnx_config.json` |
| root config | `config.json` (`decision_temperature: 0.05`) |

## What ships

| file | purpose |
|---|---|
| `src/gemmarouter/constants.mjs` | pinned repo, revision, files, thresholds, regex |
| `src/gemmarouter/protocol.mjs` | query/option rendering, sims, Null Gate, answer decoding |
| `src/gemmarouter/decider.mjs` | tokenizer, batched encoder pass, per-question head pass, queue |
| `src/gemmarouter.mjs` | public barrel |
| `test/gemmarouter.test.mjs` | offline fixture replay plus shape/fallback/dispose/serialization tests |
| `test/fixtures/gemmarouter-protocol.json` | real ids, encoder embeddings, head outputs and final answers |
| `export/gemmarouter/make_js_fixtures.mjs` | network-only fixture generator (not run by `npm test`) |

## Graph contract (verified in Node with `onnxruntime-web` 1.31 wasm)

encoder:

- in `input_ids[i64 BxL]`, `attention_mask[i64 BxL]`
- out `embeddings[f32 Bx768]` — already mean-pooled and L2-normalized

head:

- in `query_emb[f32 Bx768]`, `option_embs[f32 BxKx768]`
- out `choice_logits[f32 BxK]`, `null_logits[f32 Bx1]`,
  `probabilities[f32 BxK]`, `null_probability[f32 Bx1]`

The runtime uses `choice_logits` and `null_probability`; the final choice
distribution is the reference blend, not the head's own `probabilities`.

## Rendering

Query:

```
task: classification | query: State: {state}\nQuestion: {instructions}
```

`{state}` is the raw string for string states and compact JSON for anything
else. `""`, `null`, `undefined`, `{}` and `[]` become `(empty)`.

Option:

```
title: none | text: {key}
title: none | text: {key}: {description}
```

The bare form is used when the description is `null`, `undefined` or `""`.
`noul` always uses the fixed false/true pair:

```
title: none | text: False / No: does not match ({criteria})
title: none | text: True / Yes: matches ({criteria})
```

`choice` uses the caller's `options` as keys and `criteria[key]` as
descriptions. `score` uses the caller's ordered level labels as keys with no
descriptions. Tokenization uses `add_special_tokens: true` and no truncation;
a text over 2048 tokens raises `RangeError`, and `truncated` is always false.

## Scoring and Null Gate

`sim = dot(query_embedding, option_embedding)`. For `K <= 16`:

```
logits_i = sims_i / 0.05 + 0.15 * choice_logits_i
```

For `K > 16` the head is skipped and `logits_i = sims_i / 0.05`; those answers
carry `nullProbability: null`. Probabilities are a softmax over the final
logits; the choice is the argmax and confidence is its probability.

For `K > 2`, keys or descriptions matching
`\b(oos|out of scope|none of the listed|none of the above|cannot_answer|cannot answer|unanswerable|abstain|unknown)\b`
(case-insensitive) are null options. When a null option exists and at least one
in-scope option remains:

```
s_max = max sims over in-scope options
s_second = second-largest in-scope sim, or s_max for one in-scope option
gate_score = s_max + 0.35 * (s_max - s_second)
null_boost = (0.58 - gate_score) / 0.05
null_logit = s_max / 0.05 + null_boost
```

`nullProbability` comes from the head's `null_probability` output and is only
attached to `choice` answers.

`noul` returns probabilities keyed by the caller's no/yes labels, `noul` is
`p[yes]`, confidence is the max probability. `score` returns the expected level
index, a legend-free probabilities map keyed by the caller's level labels, and
`level`/`confidence` from the argmax.

## Fixture provenance

`export/gemmarouter/make_js_fixtures.mjs` downloads the tokenizer files,
`config.json`, the router config and both int8 graphs from the pinned HF
revision into `export/gemmarouter/.cache/`, then runs the real tokenizer and
graphs in Node:

```bash
node export/gemmarouter/make_js_fixtures.mjs
node --test test/gemmarouter.test.mjs
```

It writes `test/fixtures/gemmarouter-protocol.json` with 24 recorded texts and
7 cases: choice with 3 options, noul, score, an explicit
"none of the above" abstain option, empty state, unicode, and an over-long
query that must be refused. Each non-over-long case records the exact rendered
strings, ids, encoder embeddings, sims, head outputs, gated logits,
probabilities and answers.

Real example outputs from the int8 graphs:

| case | answer |
|---|---|
| choice-3 | `card arrival`, confidence 0.9875, `nullProbability` 8.9e-7 |
| noul | `noul` 0.5618, no 0.4382 |
| score | expected level 1.0709, Soon 0.5102 |
| abstain | `engineering` 0.7965, `nullProbability` 0.9955 |
| empty-state | `red` 0.5193, `nullProbability` 0.9221 |
| unicode | `ja` 0.5489, `nullProbability` 0.0060 |
| over-long | 3,021-token query, `RangeError` |

## Graph-config notes

- The runtime reads only `onnx/router_onnx_config.json`; a missing or
  unreachable file falls back to the pinned defaults (768 / 2048 / 0.05 /
  0.58). `decision_temperature` is honored if a config supplies it.
- `fp16` is not offered: the model card warns that float16 produces NaNs.
  Use the int8 default or the fp32 alternates.
- The same execution-provider policy opens both graphs: `["webgpu","wasm"]` on
  webgpu with one retry on `["wasm"]`, otherwise `["wasm"]`. The fallback is
  reported through `onProgress`.
- `dispose()` releases both sessions defensively through `reportOptionalFailure`.
- Score is a jev-web extension: the reference engine only implements `choice`
  and `noul`. It uses the same rendering/scoring path as choice.

## Not done here

The parent change wires this family into `src/index.mjs`, `src/index.d.ts`,
`src/registry.mjs`, the README and the demos. No browser end-to-end run was
performed; the fixtures were produced from the same graphs through
`onnxruntime-web` wasm in Node with `numThreads = 1`.
