export const DINAH_DEFAULT_MODEL = "Lukitaduarte/dinah-1";
export const DINAH_DEFAULT_REVISION = "b518a5e773597a00b13cfdae928ca1fd65c208f1";
export const DINAH_DEFAULT_FILE = "onnx/model_int8.onnx";
export const DINAH_ALT_FILE = "onnx/model_8bit.onnx";

export const DINAH_QTYPE = { noul: 0, choice: 1, score: 2 };
export const DINAH_QTYPE_NAMES = ["noul", "choice", "score"];

export const DINAH_NOUL_DESCRIPTIONS = {
  no: "The statement above is false.",
  false: "The statement above is false.",
  yes: null,
  true: null,
};

export const DINAH_PLATT = [0.7, -0.1];

export const DINAH_TEMPERATURE = [
  [1.3, 1, 1, 1, 1, 1, 1, 1],
  [1, 1, 1.4, 1.35, 1, 1, 1, 1],
  [1, 1, 1.3, 1.3, 1, 1, 1, 1],
];

export const DINAH_DEFAULTS = {
  maxLen: 8192,
  padMultiple: 64,
  batchSize: 16,
  optToken: "[OPT]",
  optTokenId: 50368,
  clsTokenId: 50281,
  sepTokenId: 50282,
  padTokenId: 50283,
  calibration: {
    temperature: DINAH_TEMPERATURE,
    platt: DINAH_PLATT,
  },
};
