export const KEV_DEFAULT_MODEL = "onnx-community/kev-0.6b-ONNX";
export const KEV_DEFAULT_REVISION = "5a827091b3d58fe4fdfc02a5a5b2ce364047d678";
export const KEV_4B_MODEL = "onnx-community/kev-4b-ONNX";
export const KEV_4B_REVISION = "195bdf73096df2bca7150223c9279af7893163c";

export const KEV_VARIANTS = {
  "0.6b": {
    model: KEV_DEFAULT_MODEL,
    revision: KEV_DEFAULT_REVISION,
    bytes: 335_000_000,
    description: "kev-0.6b, 335 MB q4f16 browser ONNX",
  },
  "4b": {
    model: KEV_4B_MODEL,
    revision: KEV_4B_REVISION,
    bytes: 2_520_000_000,
    description: "kev-4b, 2.5 GB q4 browser ONNX (3 weight shards)",
  },
};

export const KEV_FALLBACK = {
  delimiters: {
    state: "<|fim_prefix|>",
    question: "<|fim_middle|>",
    option_start: "<|box_start|>",
    option_end: "<|box_end|>",
    decide: "<|fim_suffix|>",
  },
  max_state_tokens: 8192,
  max_branch_tokens: 8192,
  max_options: 255,
};
