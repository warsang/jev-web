export const VEGA_DEFAULT_MODEL = "warsang/vega-08b-web";
export const VEGA_DEFAULT_REVISION = "d2bd4604ed770ca614745f07f623b66e89f406e4";
export const VEGA_TORSO_FILE = "onnx/torso_fp16.onnx";
export const VEGA_ENGINE_FILE = "onnx/engine.onnx";

export const VEGA_Q8_DEFAULT_MODEL = "nvkudva/vega-onnx-q8";
export const VEGA_Q8_DEFAULT_REVISION = "017c096d369ac698087f8c35a6ad8c867a7fe0f4";
export const VEGA_Q8_DEFAULT_SUBFOLDER = "v2";
export const VEGA_Q8_EMBED_FILE = "embed_q8.onnx";
export const VEGA_Q8_DECODER_FILE = "decoder_q8.onnx";
export const VEGA_Q8_ENGINE_FILE = "engine.onnx";

export const VEGA_VARIANTS = {
  fp16: {
    model: VEGA_DEFAULT_MODEL,
    revision: VEGA_DEFAULT_REVISION,
    format: "fused",
    description: "fused fp16 torso + fp32 engine, 1.7 GB (the default)",
  },
  q8: {
    model: VEGA_Q8_DEFAULT_MODEL,
    revision: VEGA_Q8_DEFAULT_REVISION,
    subfolder: VEGA_Q8_DEFAULT_SUBFOLDER,
    format: "split",
    description: "8-bit split embed + cut decoder + fp32 engine with adapters, 840 MB, wasm-only",
  },
};

export const VEGA_QTYPE = { choice: 0, score: 1, boolean: 2 };
export const VEGA_QTYPE_NAMES = ["choice", "score", "boolean"];

export const VEGA_DEFAULTS = {
  optMaxTokens: 32,
  insMaxTokens: 256,
  memoryChunks: 16,
  memoryMinTokens: 128,
  memoryChunkTokens: 128,
  prefixMinTokens: 4096,
  queryFirstMaxState: 4096,
  maxLen: 73728,
  nSteps: 12,
  risk: "0.1",
  alpha: "0.1",
};

export const VEGA_DEFAULT_THETA = [[0], [0], [0]];
