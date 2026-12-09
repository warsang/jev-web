export const D1OMNI_DEFAULT_MODEL = "onnx-community/d1-omni-600M-ONNX";
export const D1OMNI_DEFAULT_REVISION = "4ebc1b97bf1477485371c79d1cf8d5e4e8eebfa0";
export const D1OMNI_DEFAULT_FILE = "onnx/model_q4.onnx";
export const D1OMNI_Q8_FILE = "onnx/model_quantized.onnx";

export const D1OMNI_MAX_POSITIONS = 896;

export const D1OMNI_DEFAULTS = {
  maxLen: D1OMNI_MAX_POSITIONS,
  batchSize: 8,
};

export const D1OMNI_QTYPE = { choice: 0, score: 1, noul: 2 };
export const D1OMNI_QTYPE_NAMES = ["choice", "score", "noul"];

export const D1OMNI_NOUL_LABELS = ["no", "yes"];

export const D1OMNI_OPTION_PREFIX = " ";

export const D1OMNI_RESERVED = {
  state: "<|reserved_7|>",
  question: "<|reserved_8|>",
  option: "<|reserved_9|>",
  optionEnd: "<|reserved_10|>",
  decide: "<|reserved_11|>",
};

export const D1OMNI_MARKER = "<|mask|>";
export const D1OMNI_BOS = "<|startoftext|>";
export const D1OMNI_PAD = "<|pad|>";

export const D1OMNI_NOUL_TEXT = {
  false: "no, the statement does not hold",
  true: "yes, the statement holds",
};

export const D1OMNI_LICENSE = "LFM Open License v1.0";
