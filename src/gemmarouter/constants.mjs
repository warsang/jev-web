export const GEMMA_ROUTER_DEFAULT_MODEL = "Ajeet-001/embeddinggemma2-decision-router";
export const GEMMA_ROUTER_DEFAULT_REVISION = "9809b3bc520b57f29e1c2e2df74f794708796337";

export const GEMMA_ROUTER_ENCODER_FILE = "onnx/encoder_int8.onnx";
export const GEMMA_ROUTER_HEAD_FILE = "onnx/decision_head_int8.onnx";
export const GEMMA_ROUTER_FP32_ENCODER_FILE = "onnx/encoder.onnx";
export const GEMMA_ROUTER_FP32_HEAD_FILE = "onnx/decision_head.onnx";
export const GEMMA_ROUTER_CONFIG_FILE = "onnx/router_onnx_config.json";

export const GEMMA_ROUTER_EMBED_DIM = 768;
export const GEMMA_ROUTER_MAX_LEN = 2048;
export const GEMMA_ROUTER_TEMPERATURE = 0.05;
export const GEMMA_ROUTER_OPTION_WEIGHT = 0.15;
export const GEMMA_ROUTER_NULL_THRESHOLD = 0.58;
export const GEMMA_ROUTER_MARGIN_THRESHOLD = 0.4;
export const GEMMA_ROUTER_MAX_OPTIONS = 16;

export const GEMMA_ROUTER_QUERY_PROMPT = "task: classification | query: ";
export const GEMMA_ROUTER_OPTION_PROMPT = "title: none | text: ";

export const GEMMA_ROUTER_NULL_REGEX =
  /\b(oos|out of scope|none of the listed|none of the above|cannot_answer|cannot answer|unanswerable|abstain|unknown)\b/i;

export const GEMMA_ROUTER_DEFAULTS = {
  embedDim: GEMMA_ROUTER_EMBED_DIM,
  maxLen: GEMMA_ROUTER_MAX_LEN,
  temperature: GEMMA_ROUTER_TEMPERATURE,
  nullThreshold: GEMMA_ROUTER_NULL_THRESHOLD,
  marginThreshold: GEMMA_ROUTER_MARGIN_THRESHOLD,
  queryPrompt: GEMMA_ROUTER_QUERY_PROMPT,
  optionPrompt: GEMMA_ROUTER_OPTION_PROMPT,
};

export const GEMMA_ROUTER_BATCH_SIZE = 32;
