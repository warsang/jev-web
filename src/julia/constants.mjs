export const JULIA_DEFAULT_MODEL = "SupersonicLabs/Julia-1-ONNX";
export const JULIA_DEFAULT_REVISION = "82a2fadf8fccfccdc5fd4e1009ba8f1a265eb7a8";
export const JULIA_DEFAULT_FILE = "model.onnx";

export const JULIA_QTYPE = { choice: 0, score: 1, noul: 2 };
export const JULIA_QTYPE_NAMES = ["choice", "score", "noul"];

export const JULIA_MIN_OPTIONS = 2;
export const JULIA_MAX_OPTIONS = 20;
export const JULIA_MAX_LEN = 1024;

export const JULIA_DEFAULTS = {
  maxLen: JULIA_MAX_LEN,
  headLength: 256,
  padMultiple: 8,
  optionTokenLimit: 48,
  minHeadBudget: 16,
  minHeadTokens: 8,
  markerToken: "<mask>",
};
