export const STARTLUX_DEFAULT_MODEL = "QCTech/StartLux-Decision-v1.1-0.8B-Instant-ONNX";
export const STARTLUX_DEFAULT_REVISION = "af15425c4957e88351f6cb98e12af6b7f6daa28f";
export const STARTLUX_DEFAULT_FILE = "onnx/model_q4.onnx";
export const STARTLUX_Q4F16_FILE = "onnx/model_q4f16.onnx";
export const STARTLUX_FP16_FILE = "onnx/model_fp16.onnx";
export const STARTLUX_DECISION_CONFIG_FILE = "decision_config.json";
export const STARTLUX_MODEL_CONFIG_FILE = "config.json";

export const STARTLUX_DEFAULT_MAX_LEN = 262144;
export const STARTLUX_MAX_OPTIONS = 26;
export const STARTLUX_MAX_LEVELS = 10;
export const STARTLUX_ANNOTATE_MIN = 8;

export const STARTLUX_SYSTEM =
  "Apply the criterion to the evidence. Choose exactly one listed option. "
  + "Answer with its letter only.";
export const STARTLUX_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
export const STARTLUX_NOUL_INSTRUCTIONS = "Which answer fits the evidence?";
export const STARTLUX_THINK_OFF_SUFFIX = "<think>\n\n</think>\n\n";

export const STARTLUX_LETTER_TOKEN_IDS = [
  32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
  50, 51, 52, 53, 54, 55, 56, 57,
];

export const STARTLUX_TEMPERATURES = {
  noul: 1.0411,
  choice: 1.4364,
  score: 1.4021,
};

export const STARTLUX_WIDE_CHOICE = {
  group: 25,
  keep: 3,
  residual: 0.001,
};

export const STARTLUX_DEFAULTS = {
  maxLen: null,
};
