import { test } from "node:test";
import assert from "node:assert/strict";

import { createDecider } from "../src/session.mjs";

class Tensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

const QUESTIONS = [{ type: "choice", instructions: "pick", options: ["a", "b"] }];

function fakeTransformers({ logits = true, decodeThrows = false, disposeThrows = false, withWasm = true } = {}) {
  const calls = [];
  const env = withWasm ? { backends: { onnx: { wasm: {} } } } : {};
  const transformers = {
    Tensor,
    env,
    AutoTokenizer: {
      from_pretrained: async (model, options) => {
        calls.push(["tokenizer", model, options.revision]);
        options.progress_callback?.({
          status: "download",
          file: "tokenizer.json",
          loaded: 1,
          total: 2,
          progress: 50,
        });
        const tokenizer = (text) => {
          const special = { "[STATE]": 1, "[Q]": 2, "[OPT]": 3 };
          return {
            input_ids: { data: BigInt64Array.from([special[text] ?? 9], BigInt) },
          };
        };
        tokenizer.decode = () => {
          if (decodeThrows) throw new Error("decode failed");
          return "decoded";
        };
        return tokenizer;
      },
    },
    AutoModel: {
      from_pretrained: async (model, options) => {
        calls.push(["model", model, options.revision]);
        options.progress_callback?.({ status: "ready" });
        const net = async (feeds) => {
          if (!logits) return {};
          const pairs = feeds.pair_opt.dims[1];
          return { logits: { to: () => ({ data: new Float32Array(pairs) }) } };
        };
        net.dispose = async () => {
          if (disposeThrows) throw new Error("dispose failed");
        };
        return net;
      },
    },
  };
  return { transformers, calls };
}

const fetchMissing = async () => ({ ok: false, status: 404 });

test("createDecider wires progress, wasm paths and decideMany", async () => {
  const { transformers, calls } = fakeTransformers();
  const phases = [];
  const runtime = await createDecider({
    transformers,
    fetchImpl: fetchMissing,
    scope: {},
    wasmPaths: "/assets/",
    onProgress: (event) => phases.push(event.phase),
  });
  assert.equal(transformers.env.backends.onnx.wasm.wasmPaths, "/assets/");
  assert.deepEqual(phases, ["tokenizer", "model"]);
  assert.deepEqual(calls.map(([kind]) => kind), ["tokenizer", "model"]);

  const result = await runtime.decide("state", QUESTIONS);
  assert.equal(result.answers.length, 1);
  assert.equal(result.answers[0].type, "choice");
  assert.equal(result.prompts[0], "decoded");
  assert.equal(result.truncated, false);
  assert.equal(typeof result.timings.totalMs, "number");

  const many = await runtime.decideMany([
    { state: "one", questions: QUESTIONS },
    { state: "two", questions: QUESTIONS },
  ]);
  assert.equal(many.length, 2);
  await runtime.dispose();
});

test("createDecider tolerates an older runtime without wasm paths", async () => {
  const { transformers } = fakeTransformers({ withWasm: false });
  const runtime = await createDecider({
    transformers,
    fetchImpl: fetchMissing,
    scope: {},
    wasmPaths: "/assets/",
  });
  await runtime.dispose();
});

test("createDecider falls back to the token ids when decode throws", async () => {
  const { transformers } = fakeTransformers({ decodeThrows: true });
  const runtime = await createDecider({ transformers, fetchImpl: fetchMissing, scope: {} });
  const result = await runtime.decide("state", QUESTIONS);
  assert.match(result.prompts[0], /^\d/);
  await runtime.dispose();
});

test("createDecider rejects a model without logits and survives a dispose failure", async () => {
  const { transformers } = fakeTransformers({ logits: false, disposeThrows: true });
  const runtime = await createDecider({ transformers, fetchImpl: fetchMissing, scope: {} });
  await assert.rejects(runtime.decide("state", QUESTIONS), /has no `logits`/);
  await runtime.dispose();
});

test("createDecider selects webgpu when the scope exposes an adapter", async () => {
  const { transformers } = fakeTransformers();
  const runtime = await createDecider({
    transformers,
    fetchImpl: fetchMissing,
    scope: { navigator: { gpu: { requestAdapter: async () => ({}) } } },
  });
  assert.equal(runtime.info.device, "webgpu");
  assert.equal(runtime.info.dtype, "q4f16");
  await runtime.dispose();
});
