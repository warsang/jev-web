export const CLEF_DEFAULT_MODEL = "warsang/clef-text-0.6b-web";
export const CLEF_DEFAULT_REVISION = "d01e9cfd11e66d593e9c517bb2bc204ffbf67623";
export const CLEF_DEFAULT_FILE = "onnx/clef_text_fp16.onnx";

export const CLEF_DEFAULT_MAX_LEN = 16384;

export const CLEF_SYSTEM_PROMPT =
  "Read the complete state and schema. Decide every field jointly. Each answer "
  + "must be exactly one of that field's allowed options.";

export const CLEF_QTYPE = { noul: 0, choice: 1, score: 2 };
export const CLEF_QTYPE_NAMES = ["noul", "choice", "score"];

export const CLEF_NOUL_DESCRIPTIONS = {
  true: "The proposition is true or the answer is yes.",
  false: "The proposition is false or the answer is no.",
};

export const CLEF_DEFAULTS = {
  maxLen: CLEF_DEFAULT_MAX_LEN,
  maxStateTokens: null,
};
