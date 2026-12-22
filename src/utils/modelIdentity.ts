/**
 * Which model a file, folder or repository name stands for (SC-6): its words and version numbers, and its size
 * ("27B"), without what only says how the weights are packed or who uploaded them. Two names are the same model when
 * their words are the same; a word this file does not know ("mini", "abliterated", "Coder") makes another model.
 */

export interface ModelIdentity {
  /** "3.8 qwen", "4 mini phi": sorted, each once. Empty when the name says nothing ("model.safetensors"). */
  words: string;
  /** "27b", "e4b"; empty when the name gives no size. */
  scale: string;
}

/** Packaging, chat tuning (left out of file names as often as not) and makers named inside the model's name ("Meta-Llama"). */
const IGNORED_WORDS = new Set([
  "gguf", "ggml", "mlx", "safetensors", "model", "models", "hf", "ud", "imatrix", "qat", "awq", "gptq", "kquant", "dwq", "bnb",
  "optimized", "bare", "speed", "gsq", "rco", "tensorfold", "official",
  "instruct", "it", "chat",
  "community", "lmstudio", "nvidia", "google", "meta", "microsoft", "mistralai", "openai", "ibm", "v",
]);

/** Whose repositories the catalogue lists (its test compares the two): "publisher_model" is how many files are named. */
export const PUBLISHERS = new Set([
  "bartowski", "bobclawblaw", "deepreinforce-ai", "ggml-org", "google", "ibm-granite",
  "ista-daslab", "liquidai", "lmstudio-community", "meta-llama", "meta-models", "microsoft",
  "minimaxai", "mistralai", "mlx-community", "moonshotai", "nanbeige", "nvidia",
  "openbmb", "ornith-ai", "prism-ml", "qwen", "recursivesi", "tensorfold",
  "unsloth", "velaia", "vontra", "xhtoken", "youssofal", "zai-org",
]);

/** Prediction heads baked into the weights. A build without them is another row: it cannot do what the row offers. */
const MTP_WORDS = ["mtp", "mtplx"];

const PACKAGING = [
  // Q4_K_M, IQ4_XS, DQ3_K_M, TQ2_0, Q8
  /(?<![a-z0-9])[dit]?q\d+(?:k[sml])?(?:[-_](?:k|xxs|xs|s|m|l|xl|xxl|nl|\d)(?![a-z0-9]))*(?![a-z0-9])/g,
  /(?<![a-z0-9])\d+(?:\.\d+)?[-_ ]?(?:bits?|bpw)(?![a-z0-9])/g,
  /(?<![a-z0-9])(?:(?:bf|fp|f|int|mxfp|nvfp)\d+|exl\d|mix\d+k?|i1|\d+gb)(?![a-z0-9])/g,
  // One part of a split file.
  /(?<![a-z0-9])\d{5}-of-\d{5}(?![a-z0-9])/g,
  // The active size and the experts of a mixture: A3B, 16E.
  /(?<![a-z0-9])(?:a\d+(?:\.\d+)?b|\d+e)(?![a-z0-9])/g,
];
const SCALE = /(?<![a-z0-9.])e?\d+(?:\.\d+)?b(?![a-z0-9])/g;

export function modelIdentity(name: string): ModelIdentity {
  // Brackets in a catalogue name hold remarks: "(24 GB card)".
  let rest = name.toLowerCase().replace(/\([^)]*\)/g, " ");
  const [, publisher, own] = rest.match(/^([^_]+)_([a-z].*)$/) ?? []; // not "qwen_3.6": there it is the model's own name
  if (PUBLISHERS.has(publisher)) rest = own;
  for (const pattern of PACKAGING) rest = rest.replace(pattern, " ");
  const scales = new Set(rest.match(SCALE) ?? []);
  const words = rest.replace(SCALE, " ").match(/[a-z]+|\d+(?:\.\d+)*/g) ?? [];
  return {
    words: [...new Set(words.filter((word) => !IGNORED_WORDS.has(word)))].sort().join(" "),
    scale: [...scales].sort().join(" "),
  };
}

export function saysAllOf(outer: ModelIdentity, inner: ModelIdentity): boolean {
  const words = new Set(outer.words.split(" "));
  return inner.words.split(" ").every((word) => words.has(word)) && (!inner.scale || outer.scale === inner.scale);
}

/**
 * The model of a file, from its own name and then its folders, nearest first. A folder counts when the file's name
 * says nothing ("model.gguf"), or when it says all the file does and more ("flint.gguf" in "flint-v1.1-GGUF").
 */
export function identityOfNames(names: string[]): ModelIdentity | null {
  let known: ModelIdentity | null = null;
  for (const name of names) {
    const identity = modelIdentity(name);
    if (identity.words && (!known || saysAllOf(identity, known))) known = identity;
  }
  return known;
}

/** What a catalogue row calls its model: the repository's name, and the name people read. */
export interface RowIdentity {
  repo: ModelIdentity;
  name: ModelIdentity;
  paramsB: number;
}

export function rowIdentity(row: { repo: string; name: string; paramsB: number }): RowIdentity {
  const repo = modelIdentity(row.repo.split("/").pop() ?? "");
  // The name people read often leaves the heads out or in brackets.
  const heads = MTP_WORDS.filter((word) => repo.words.split(" ").includes(word));
  return { repo, name: modelIdentity([row.name, ...heads].join(" ")), paramsB: row.paramsB };
}

export function isSameModel(model: ModelIdentity, row: RowIdentity): boolean {
  if (model.words !== row.repo.words && model.words !== row.name.words) return false;
  // Without a size the name could be any size of the family, unless the repository gives none either ("phi-4").
  if (!model.scale) return !row.repo.scale;
  const rowScale = row.repo.scale || row.name.scale;
  if (rowScale) return model.scale === rowScale;
  const billions = Number.parseFloat(model.scale.replace(/^e/, ""));
  return !(row.paramsB > 0) || Math.abs(billions - row.paramsB) <= row.paramsB * 0.15;
}
