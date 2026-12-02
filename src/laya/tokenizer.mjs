import { fetchCachedBytes } from "../fetch.mjs";

async function fetchJson(url, file, { fetchImpl, onProgress }) {
  const bytes = await fetchCachedBytes(url, {
    fetchImpl,
    onProgress: (p) => onProgress?.({ ...p, phase: "tokenizer", file }),
  });
  return JSON.parse(new TextDecoder().decode(bytes));
}

export async function loadLayaTokenizer({
  urlBase,
  fetchImpl = fetch,
  transformers = null,
  onProgress = null,
} = {}) {
  if (!urlBase) throw new TypeError("loadLayaTokenizer: urlBase is required");
  const base = urlBase.endsWith("/") ? urlBase : `${urlBase}/`;
  const [tokenizerJSON, tokenizerConfig] = await Promise.all([
    fetchJson(`${base}tokenizer.json`, "tokenizer.json", { fetchImpl, onProgress }),
    fetchJson(`${base}tokenizer_config.json`, "tokenizer_config.json", { fetchImpl, onProgress }),
  ]);
  const tf = transformers ?? (await import("@huggingface/transformers"));
  const className = String(tokenizerConfig?.tokenizer_class ?? "PreTrainedTokenizer")
    .replace(/Fast$/, "");
  const Cls = tf[className] ?? tf.PreTrainedTokenizer;
  if (typeof Cls !== "function") {
    throw new Error(`loadLayaTokenizer: no tokenizer class for "${className}"`);
  }
  return new Cls(tokenizerJSON, tokenizerConfig);
}

export function layaTokenizerAdapter(tok) {
  const idOf = (prop, text) => {
    const direct = tok?.[prop];
    if (Number.isFinite(direct)) return Number(direct);
    const ids = tok.encode?.(text) ?? tok(text, { add_special_tokens: true }).input_ids?.data;
    return Number(Array.from(ids ?? [])[0] ?? 0);
  };
  return {
    encode: (text) => Array.from(tok(text, { add_special_tokens: false }).input_ids.data, Number),
    decode: (ids) => {
      try {
        return tok.decode(Array.from(ids), { skip_special_tokens: false });
      } catch {
        return Array.from(ids).join(" ");
      }
    },
    ids: {
      cls: idOf("cls_token_id", "[CLS]"),
      sep: idOf("sep_token_id", "[SEP]"),
      mask: idOf("mask_token_id", "[MASK]"),
    },
    pad: idOf("pad_token_id", "[PAD]"),
  };
}
