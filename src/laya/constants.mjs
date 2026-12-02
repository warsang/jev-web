export const LAYA_DEFAULT_MODEL = "alfred361/laya-typed-decisions-web-q8";
export const LAYA_DEFAULT_REVISION = "96f637c0bee046dce5c61a3174de9f7cdcf09ace";
export const LAYA_DEFAULT_SUBFOLDER = "v1";

export const LAYA_DEFAULT_TEMPERATURES = [1.0148024559020996, 1.0374259948730469, 1.0575125217437744];
export const LAYA_DEFAULT_TEMPERATURES_BY_OPTIONS = {
  "choice:3-5": 1.7601518630981445,
  "choice:6-10": 1.0000158548355103,
  "score:3-5": 1.2514300346374512,
  "noul:2": 1.983399510383606,
  "choice:11+": 0.10058280825614929,
  "choice:2": 1.9063563346862793,
};
export const LAYA_DEFAULT_MAX_LEN = 1024;
export const LAYA_DEFAULT_HEAD_MAX_LEN = 256;
export const LAYA_DEFAULT_MAX_PREFIXES = 6;

export const LAYA_QTYPE = { choice: 0, score: 1, noul: 2 };
const QTYPE_NAMES = { 0: "choice", 1: "score", 2: "noul" };

export const LAYA_TEMP_MIN = 0.5;
export const LAYA_TEMP_MAX = 5;

export function clampTemperature(t, lo = LAYA_TEMP_MIN, hi = LAYA_TEMP_MAX) {
  const n = Number(t);
  if (!Number.isFinite(n)) return 1;
  return Math.min(hi, Math.max(lo, n));
}

export function layaTempBucket(qtype, k) {
  const size = k <= 2 ? "2" : k <= 5 ? "3-5" : k <= 10 ? "6-10" : "11+";
  return `${QTYPE_NAMES[qtype]}:${size}`;
}
