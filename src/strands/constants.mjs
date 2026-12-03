export const STRANDS_DEFAULT_MODEL = "onnx-community/strands-decider-2B-hobson-v19-ONNX";
export const STRANDS_DEFAULT_REVISION = "31a83e0244b26d939ae33f87189d6c8204003e53";
export const STRANDS_DEFAULT_FILE = "onnx/model_quantized.onnx";
export const STRANDS_Q4F16_FILE = "onnx/model_q4f16.onnx";

export const STRANDS_VARIANTS = {
  "hobson-v19": {
    model: STRANDS_DEFAULT_MODEL,
    revision: STRANDS_DEFAULT_REVISION,
    description: "2B qwen3.5 torso, 1.8 GB q8 (the default)",
  },
  "qwen3.5-v1": {
    model: "warsang/strands-decider-2b-qwen3v1-web",
    revision: "5a5c936ac501379211b64181239301c95e2675d1",
    description: "2B qwen3.5 torso, 3.7 GB fp16 (exported by "
      + "export/strands-decider/; quantization pending — see RESUME.md)",
  },
};

export const STRANDS_TEMPERATURE = 0.9627721607677362;
export const STRANDS_TEMPERATURE_BY_KIND = {
  noul: 0.9107136998460428,
  choice: 0.734189596436441,
  score: 1.32780942142348,
};
export const STRANDS_ORDINAL_SMOOTHING = 0.1;
export const STRANDS_DEFAULT_MAX_LEN = 4096;
export const STRANDS_MAX_QUESTION_FRACTION = 0.75;

export const STRANDS_KIND = { choice: "choice", score: "score", noul: "noul" };

export const STRANDS_CONFIG_FILES = [
  "strands_decider_config.json",
  "hobson_config.json",
];
