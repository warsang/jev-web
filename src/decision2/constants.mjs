export const DECISION2_DEFAULT_MODEL = "onnx-community/Decision-2.0-Kai-0.6B-ONNX";
export const DECISION2_DEFAULT_REVISION = "13ab55013ab1";
export const DECISION2_DEFAULT_FILE = "onnx/model_quantized.onnx";
export const DECISION2_MAX_INPUT_TOKENS = 8192;

export const DECISION2_EOS_MODEL = "onnx-community/Decision-2.0-Eos-0.8B-ONNX";
export const DECISION2_EOS_REVISION = "6369be38417e";
export const DECISION2_SOL_MODEL = "onnx-community/Decision-2.0-Sol-2B-ONNX";
export const DECISION2_SOL_REVISION = "5b3478e05ce3";

export const DECISION2_VARIANTS = {
  kai: {
    model: DECISION2_DEFAULT_MODEL,
    revision: DECISION2_DEFAULT_REVISION,
    maxLength: 8192,
    description: "0.6B, 0.61 GB q8",
  },
  eos: {
    model: DECISION2_EOS_MODEL,
    revision: DECISION2_EOS_REVISION,
    maxLength: 16384,
    description: "0.8B, q8/q4f16",
  },
  sol: {
    model: DECISION2_SOL_MODEL,
    revision: DECISION2_SOL_REVISION,
    maxLength: 16384,
    description: "2B, q8/q4f16",
  },
};

export const DECISION2_NOUL_DESCRIPTIONS = { false: "No", true: "Yes" };
export const DECISION2_SUFFIX =
  "Select the single option best supported by the context and instructions.";
