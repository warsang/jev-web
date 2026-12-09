# d1-omni (LiquidAI d1-omni-600M) browser family — resume notes

Status: **implemented, fixture-backed, offline tests green.** The family runs the
pinned text graph of `onnx-community/d1-omni-600M-ONNX` through
`onnxruntime-web`, tokenizes with a lazy `@huggingface/transformers`
`AutoTokenizer`, mirrors LiquidAI's `prompt.py` for the text path, and replays
real graph outputs in `test/d1omni.test.mjs`.

## Pinned checkpoint

| field | value |
|---|---|
| repo | `onnx-community/d1-omni-600M-ONNX` |
| base model | `LiquidAI/d1-omni-600M` |
| revision | `4ebc1b97bf1477485371c79d1cf8d5e4e8eebfa0` |
| default graph | `onnx/model_q4.onnx` (443,338 B) + `onnx/model_q4.onnx_data` (244,221,440 B), 0.24 GB, 4-bit embedding + trunk + head |
| alternate graph | `onnx/model_quantized.onnx` + `onnx/model_quantized.onnx_data` (405,883,392 B), selectable via `file` |
| license | **LFM Open License v1.0** (© Liquid AI, Inc.; commercial-use threshold applies) |
| license text | https://huggingface.co/LiquidAI/d1-omni-600M/blob/main/LICENSE |

The graph takes exactly `input_ids` int64 `[B,L]`, `attention_mask` int64
`[B,L]`, `prefix_len` int64 `[B]`, `marker_pos` int64 `[B,K]`, `marker_mask`
int64 `[B,K]`, `qtype` int64 `[B]` and returns `logits` float32 `[B,K]`. Text
requests set every `prefix_len` to 0. The graph was verified to report those
names in that order (sorted) by the fixture generator.

The model is a bidirectional LFM2.5-Encoder trunk with a `<|mask|>` marker
readout. The ONNX repository also ships a SigLIP2 vision encoder, a
FastConformer audio encoder and the `decision_*` graphs, plus
`embed_tokens_*`. **This family is text-only**: vision, audio, the media
prefix and the split `embed_tokens`/`decision` graphs are out of scope. Only
`model_q4.onnx` (or the q8 alternate) is loaded.

## Prompt layout (mirrors `prompt.py`)

`prompt.py` (LiquidAI/d1-omni-600M, `main`) builds one sequence per question:

```
<|startoftext|> <|reserved_7|> state <|reserved_8|> instructions
  <|reserved_9|> <|mask|> option_0 <|reserved_10|>
  <|reserved_9|> <|mask|> option_1 <|reserved_10|> ...
  <|reserved_11|>
```

`marker_pos` records the index of every `<|mask|>`. `qtype` is
`{choice: 0, score: 1, noul: 2}`. Option texts:

- `choice` — `label` when the criterion is missing / `null` / `""`, otherwise
  `label: <criterion>`;
- `score` — `level <i>: <criterion>` for the caller's ordered levels;
- `noul` — `false: <criterion>` / `true: <criterion>`, falling back to
  `no, the statement does not hold` / `yes, the statement holds`.

A criterion that is not a string is serialized as JSON with Python
`json.dumps` spacing (`", "` / `": "`). A non-string state is serialized the
same way (insertion order, unicode preserved), exactly like `serialize()` in
`prompt.py`. Every encoded text (state, instructions, option) is passed
through `escape()`, which rewrites `<|name|>` to `<¦name¦>` (U+00A6) so
caller text cannot forge a delimiter or the marker. Every option text is
prefixed with one space (`D1OMNI_OPTION_PREFIX`) before tokenizing.

`prompt.py` truncates the state/instructions/options to a computed budget and
the whole sequence to `max_len`. This family follows the jev house rule of
never truncating: it builds the full sequence and raises `RangeError` when it
exceeds `maxLen`. With the short fixture cases the layouts are byte-identical
to `prompt.py`; the generator cross-checks the JS layout against its own
independent port of `prompt.py` before writing the fixture.

The README says text decisions get 896 positions, so `D1OMNI_MAX_POSITIONS`
and the default `maxLen` are 896. `config.json` is fetched only to record
`info.configSource`; `maxLen` is not read from it (its `image_text_length` is
896 and `max_length` is 16384). Callers may override `maxLen`.

## Math

No temperature is applied (the README says text decisions carry none, even
though `config.json` still lists the upstream tuning table). For each row:

```
probabilities = softmax(logits[0..count-1])
```

- `choice`: argmax, keyed by the caller's labels;
- `score`: expected level index `sum(i * p_i)`, plus argmax `level` and a
  `legend`;
- `noul`: `noul = p(slot 1)` with probabilities keyed `no` / `yes`.

`prompt.py`'s `answer()` returns `probs[0]` for a `noul` while its comment
claims the probabilities are `[yes, no]`; the graph's slot 0 is `false`
(`render_options` writes `false` first) and the ONNX repository's
`conversion/parity_text.py` reverses the vector (`p = p[::-1]`). This family
therefore follows the graph and the parity script: slot 1 is `yes`.

## Batching

Rows are grouped up to `batchSize` (default 8) and right-padded with
`<|pad|>`; `attention_mask` is 0 on padding. Because padding is on the right,
absolute `marker_pos` values need no offset (offset 0, matching the reference,
which always lays the state out first). `marker_mask` is 0 on unused marker
slots; the graph writes `-10000` into those logit columns and the decoder
reads only each row's own option count.

The q4 graph is not perfectly batch-invariant: a row's logits can shift by
about 1e-6 when neighbours share the forward pass (e.g. `4.338472` alone vs
`4.338473` in a batch). This is quantization noise, not a layout difference;
top answers are unchanged. The fixture stores the real single-row and real
batched outputs and the tests replay each path against its own recording.

## Fixture provenance

`export/d1omni/make_js_fixtures.mjs` is the only network-using file. It
downloads `config.json`, `tokenizer.json`, `onnx/model_q4.onnx` and
`onnx/model_q4.onnx_data` from the pinned revision, then runs
`onnxruntime-web` in Node (`numThreads = 1`, wasm paths pointed at the linked
`node_modules`). External weights are handed to the session as:

```js
{ externalData: [{ path: "model_q4.onnx_data", data }] }
```

(`path` must match the `location` recorded inside the `.onnx` protobuf; this
build accepts the same `{ path, data }` shape as the other jev families).
The generator records, for every case:

- the config and the special-token ids (`bos`, `pad`, `reserved_7..11`,
  `mask`);
- the real tokenizer pieces for state, instructions and every option;
- the laid-out `ids`, absolute `marker_pos` and `qtype`;
- the real graph `logits` for each single-row forward and for the full batch;
- the final probabilities and answers.

Command:

```bash
node export/d1omni/make_js_fixtures.mjs
```

Downloads are cached in `%TEMP%/d1-omni-600m-fixtures` on Windows (override
with `D1OMNI_CACHE`). The generator writes `test/fixtures/d1omni-protocol.json`
and fails if the JS layout disagrees with its independent `prompt.py` port.

Cases: `choice` with 3 options + `noul` + `score` with 4 levels in one batch,
a unicode object state with a `choice` and a `noul`, and an over-long refusal
(2032 real tokens against the 896 window; no graph call, `RangeError`
expected).

### Real outputs

`mixed-choice-noul-score` (single-row forwards):

- `choice`: `billing`, `p(billing)=0.9997693`, confidence `0.9997693`;
- `noul`: `p(yes)=0.99997397`, confidence `0.99997397`;
- `score`: `2.00843387`, level `2` (`moderate`), confidence `0.91330743`.

`unicode-object-state`:

- `choice`: `refund`, `p(refund)=0.99993147`;
- `noul`: `p(yes)=0.99999987`.

The batched forwards reproduce the same answers.

## Exports from `src/d1omni.mjs`

`createD1OmniDecider`, `renderD1OmniContent`, `buildD1OmniPrompt`,
`d1OmniMarkers`, `d1OmniQuestionType`, `d1OmniAnswersFromLogits`,
`D1OMNI_DEFAULT_MODEL`, `D1OMNI_DEFAULT_REVISION`, `D1OMNI_DEFAULT_FILE`,
`D1OMNI_Q8_FILE`, `D1OMNI_DEFAULTS`, `D1OMNI_QTYPE`, `D1OMNI_QTYPE_NAMES`,
`D1OMNI_NOUL_LABELS`, `D1OMNI_OPTION_PREFIX`, `D1OMNI_MAX_POSITIONS`.

`createD1OmniDecider` options: `model`, `revision`, `file`, `ort`,
`transformers`, `fetchImpl`, `wasmPaths`, `device`, `sessionFactory`,
`onProgress`, `batchSize`, `maxLen`, `scope`. `info` is
`{family: "d1-omni", model, revision, file, device, maxLen, configSource}`;
`device` is the device actually opened (after a webgpu→wasm fallback) and
`configSource` is the `config.json` URL or `null`.

## Deltas from the reference worth knowing

- **No truncation**: over-long requests throw `RangeError` instead of being
  truncated (house rule).
- **`choice` labels**: `prompt.py` iterates `criteria.items()`; this family
  iterates the caller's `options` (criteria provide the descriptions). For the
  usual case where both carry the same keys in the same order the prompt is
  identical.
- **`noul` slot**: `p(slot 1)` is `yes` (see Math above), not `probs[0]`.
- **No temperature**, per the ONNX README.
- **`D1OMNI_OPTION_PREFIX`** is the single leading space added before every
  option text. The audio-only `option_000: description` form is out of scope.
- **JSON state**: Python `json.dumps` spacing and insertion order, not the
  compact sorted-key render used by dinah/clef. JavaScript still orders
  integer-like object keys numerically.

## Verification

```bash
node --test test/d1omni.test.mjs
npx eslint src/d1omni src/d1omni.mjs test/d1omni.test.mjs --max-warnings 0
npx c8 --include="src/d1omni/*" --include="src/d1omni.mjs" --reporter=text node --test test/d1omni.test.mjs
```

Coverage: **100% statements, 100% branches, 100% functions, 100% lines** for
`src/d1omni/*` and `src/d1omni.mjs`.

## Not done here

Registration in `src/index.mjs` / `src/registry.mjs`, type declarations,
README/demo wiring and package keywords are intentionally left to the parent
agent. Vision, audio, prefix media, the split `embed_tokens`/`decision` graphs
and any image/voice preprocessing are out of scope. No shared file outside
`src/d1omni*`, `test/d1omni.test.mjs`,
`test/fixtures/d1omni-protocol.json` and `export/d1omni/` was changed.
