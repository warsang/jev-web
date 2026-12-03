export const BEKKO_DEFAULT_MODEL = "hotchpotch/bekko-system-one-v0-17m";
export const BEKKO_DEFAULT_REVISION = "b886a1f9b91f4e8368d7830080d52d955e2c8dfa";
export const BEKKO_DEFAULT_SUBDIR = "onnx_browser";
export const BEKKO_68M_MODEL = "hotchpotch/bekko-system-one-v0-68m";
export const BEKKO_68M_REVISION = "ab7685f23e5edbc1acb12ced4f2c4e12591efa69";
export const BEKKO_400M_MODEL = "hotchpotch/bekko-system-one-v0-400m";
export const BEKKO_400M_REVISION = "1960df5602bd93cc8d336fdebd9fb68a30926e13";

export const BEKKO_VARIANTS = {
  "17m": {
    model: BEKKO_DEFAULT_MODEL,
    revision: BEKKO_DEFAULT_REVISION,
    bytes: 29_000_000,
    description: "17m, 29 MB browser ONNX",
  },
  "68m": {
    model: BEKKO_68M_MODEL,
    revision: BEKKO_68M_REVISION,
    bytes: 196_342_909,
    description: "68m, 196 MB browser ONNX",
  },
  "400m": {
    model: BEKKO_400M_MODEL,
    revision: BEKKO_400M_REVISION,
    bytes: 1_426_199_724,
    description: "400m, 1.43 GB browser ONNX",
  },
};

export const BEKKO_ATTENTION_BUDGET = 1_048_576;

export const BEKKO_DEFAULT_YES = "Yes, the condition in the question holds.";
export const BEKKO_DEFAULT_NO = "No, the condition in the question does not hold.";
export const BEKKO_NOUL_DESCRIPTIONS = { true: BEKKO_DEFAULT_YES, false: BEKKO_DEFAULT_NO };
