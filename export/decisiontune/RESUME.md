# decisiontune family — resume notes

## Status

Complete. `src/decisiontune/` (constants, protocol, decider), `src/decisiontune.mjs`,
`test/decisiontune.test.mjs`, `test/fixtures/decisiontune-protocol.json`, and this
generator directory are in place. Registration in `src/index.mjs`, `src/registry.mjs`,
`src/index.d.ts`, docs, and demos are deliberately left to the parent agent.

## Pinned model

- repo: `decision-tune/decisiontune-1.0`
- revision: `fc8bed9a4f8e0f64f2769e761e036b2ae555f78d`
- graph: `onnx/model.onnx`, 1,579,877,218 bytes, fp32, Apache-2.0
- ModernBERT-large, 28 layers, hidden 1024, 8192-token context

Verified file hashes (SHA-256) at generation time:

| file | sha256 |
| --- | --- |
| `config.json` | `de3aa35c31c0b6a7e1eed42c7f6195d20f6092c9846b1447888e42f914809890` |
| `tokenizer.json` | `6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30` |
| `onnx/model.onnx` | `cb78a8217d627fd7b17335c5d849184bd470d9c3d4dbc0537de7831162bd4c94` |

The graph hash equals the Hugging Face LFS oid, so the fixture logits come from the
pinned weights.

## Reference behaviour (read from the pinned `engine.py`)

The brief described the layout as `[CLS] + instructions + [SEP] + ([MASK] + option + [SEP])+ + state + [SEP]`.
The actual pinned `engine.py` — and the docstring at the top of that file — is:

```
[CLS] instructions [SEP] ([MASK] option)+ [SEP] state [SEP]
```

There is **no `[SEP]` after each option**; one `[SEP]` closes the option block. This
implementation follows `engine.py`. The real graph output confirms it: the README's
published example ("The order arrived broken." / billing / shipping / tech) reproduces
at 7.9% / 71.2% / 20.9%, exactly the numbers in the model card image, while a
`[SEP]`-per-option variant would tokenize differently.

Other details taken from `engine.py`:

- `clean()` strips `[MASK] [CLS] [SEP] [PAD] [UNK]` from instructions, options, and state.
- `positions` are the token indices of the `[MASK]` tokens, passed rank-1.
- `logits` is rank-1 (`[n]`); the decider rejects anything else.
- no truncation: a sequence longer than `max_position_embeddings` raises `RangeError`.
- `yes_no` renders `["yes", "no"]`, so `P(yes) = softmax(logits)[0]`. The runtime
  renders `options[1]` ("yes") first and keys probabilities `no` / `yes`.

`length` in `decide()` is the longest laid-out sequence among the questions. The
reference does one sequence per question, so there is no single batch length; fixtures
use one question per case, where the value is exact.

## Fixture generation

`node export/decisiontune/make_js_fixtures.mjs`

The script downloads `config.json`, `tokenizer.json`, `tokenizer_config.json`, and
`onnx/model.onnx` into `%TEMP%\decisiontune-fixtures\model` (override with
`DECISIONTUNE_MODEL_DIR`; cached files are reused). It tokenizes with
`@huggingface/transformers` `AutoTokenizer` and runs the graph with the
`onnxruntime-node` already present in `node_modules` (1.30.0). No dependency was
installed or added; nothing outside the repo was left behind beyond the model cache.

Cases: choice with 3 described options, noul, score with 5 levels, object state,
special-token stripping, and an over-long sequence. Each case records the rendered
option texts, the tokenized pieces the JS `encode()` stub replays, exact ids,
positions, the real rank-1 graph logits, softmax probabilities, and the decoded answer.

The over-long case is a 9,000-word filler state: the fixture records its real
`length` (9,018 > 8,192) and mask positions but not the 9,018 ids (kept small). The
test asserts the recorded over-length and then drives `RangeError` through the encoded
layout.

Real outputs recorded in the fixture:

- `choice-3`: shipping 0.71196281, tech 0.20869983, billing 0.07933736 (matches the
  published model-card example).
- `noul`: P(yes) = 0.99602062.
- `score-5`: expected level 0.99247492, most likely level 1 ("Low"), confidence
  0.45679769.
- `object-state`: gift card 0.6427043.
- `special-tokens`: refund 0.88665007 after stripping every special-token spelling.

## Verification

```
node --test test/decisiontune.test.mjs
npx eslint src/decisiontune src/decisiontune.mjs test/decisiontune.test.mjs --max-warnings 0
npx c8 --include="src/decisiontune/*" --include="src/decisiontune.mjs" node --test test/decisiontune.test.mjs
```

16 tests pass, ESLint is clean. Coverage: 98.09% statements, 90.47% branches, 90.9%
functions, 98.09% lines. The only uncovered block is the default `createSession`
closure in `decider.mjs` (the browser fetch path), because every test injects a
`sessionFactory`.

## Contracts the parent must wire

- public entry: `src/decisiontune.mjs`
- decider info: `{ family: "decisiontune", model, revision, file, device, maxLen }`
- `decide(state, questions)` → `{ answers, truncated, length, prompts, timings }`
- `truncated` is always `false`; over-length input throws `RangeError`
- works offline with injected `ort`, `transformers`, `sessionFactory`, and `fetchImpl`
