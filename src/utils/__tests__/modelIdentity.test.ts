import { describe, expect, it } from "vitest";
import { findCatalogVariantForLibraryItem, findLibraryItemForVariant, libraryVariantMatchScore } from "../library";
import { PUBLISHERS } from "../modelIdentity";
import type { LibraryItem, ModelFamily, ModelVariant } from "../../types";

declare const require: (id: string) => unknown;
const { readFileSync } = require("node:fs") as { readFileSync: (p: URL, enc: string) => string };

/** The shipped catalogue, read from its source, so a new row is held to the same rules. */
const ROWS: ModelVariant[] = readFileSync(new URL("../../../backend_service/catalog/text_models.py", import.meta.url), "utf8")
  .split('"id": "')
  .filter((block) => block.includes('"repo": "'))
  .map((block) => {
    const text = (key: string) => block.match(new RegExp(`"${key}": "([^"]*)"`))![1];
    return {
      id: block.split('"')[0], familyId: "", name: text("name"), repo: text("repo"), link: "", sizeGb: 0,
      paramsB: Number(block.match(/"paramsB": ([\d.]+)/)![1]), format: text("format"), quantization: text("quantization"),
      ggufFile: block.match(/"ggufFile": "([^"]*)"/)?.[1], capabilities: [], note: "", contextWindow: "", estimatedMemoryGb: null, estimatedCompressedMemoryGb: null,
      availableLocally: false, launchMode: "direct", backend: text("backend"),
    } as ModelVariant;
  });
const FAMILIES = [{ variants: ROWS } as unknown as ModelFamily];

const FORMATS: Record<string, [string, string]> = { gguf: ["GGUF", "llama.cpp"], mlx: ["MLX", "mlx"], hf: ["Transformers", "mlx"] };
function item(path: string, kind: string): LibraryItem {
  const [format, backend] = FORMATS[kind];
  const cached = path.match(/models--([^/\\]+)/);
  const name = cached ? cached[1].replace(/--/g, "/") : path.split(/[\\/]/).pop()!.replace(/\.gguf$/, "");
  return { name, path, format, backend, quantization: null, sizeGb: 5, lastModified: "", actions: [], modelType: "text" } as unknown as LibraryItem;
}
const matched = (path: string, kind: string) => findCatalogVariantForLibraryItem(FAMILIES, item(path, kind))?.repo ?? null;

describe("which catalogue row a model on disk is (SC-6)", () => {
  it("reads the whole catalogue", () => {
    expect(ROWS.length).toBeGreaterThan(150);
  });

  const kindOf = (row: ModelVariant) => (row.format === "GGUF" ? "gguf" : row.format === "MLX" ? "mlx" : "hf");
  const owner = (row: ModelVariant) => row.repo.split("/")[0];
  const base = (row: ModelVariant) => row.repo.split("/")[1];
  const file = (row: ModelVariant) => row.ggufFile?.split("/").pop();
  const hasHeads = (row: ModelVariant) => /mtp/i.test(row.repo);

  it("every catalogue row is found by its own repository: in the cache, and as a folder that names its publisher", () => {
    for (const row of ROWS) {
      const cached = item(`/hub/models--${row.repo.replace("/", "--")}`, kindOf(row));
      expect(findCatalogVariantForLibraryItem(FAMILIES, cached)?.repo, row.id).toBe(row.repo);
      expect(findLibraryItemForVariant([cached], row), row.id).toBe(cached);
      expect(matched(`/models/${row.repo}`, kindOf(row)), row.id).toBe(row.repo);
      expect(matched(`/models/${owner(row)}_${base(row)}`, kindOf(row)), row.id).toBe(row.repo);
      if (row.ggufFile) expect(matched(`/models/${row.repo}/${row.ggufFile}`, "gguf"), row.id).toBe(row.repo);
    }
  });

  it("and by its name or its file alone, where only a row with the very same name may come first", () => {
    for (const row of ROWS) {
      const byFolder = findCatalogVariantForLibraryItem(FAMILIES, item(`/models/${base(row)}`, kindOf(row)))!;
      expect(base(byFolder), row.id).toBe(base(row));
      if (!row.ggufFile) continue;
      for (const path of [`/models/${file(row)}`, `/Users/me/Downloads/${file(row)}`, `/models/${base(row)}/${file(row)}`]) {
        const found = findCatalogVariantForLibraryItem(FAMILIES, item(path, "gguf"))!;
        expect([file(found), hasHeads(found)], path).toEqual([file(row), hasHeads(row)]);
      }
    }
  });

  it("no row's own names fit a row of another size, or one with prediction heads the row does not have", () => {
    for (const row of ROWS) {
      const names = [`/models/${base(row)}`, `/models/${owner(row)}_${base(row)}`, ...(row.ggufFile ? [`/models/${base(row)}/${file(row)}`] : [])];
      for (const other of ROWS) {
        if (!names.some((path) => libraryVariantMatchScore(item(path, kindOf(row)), other) > 0)) continue;
        expect(hasHeads(other), `${row.id} fits ${other.id}`).toBe(hasHeads(row));
        if (row.paramsB && other.paramsB) expect(Math.abs(row.paramsB - other.paramsB) / row.paramsB, `${row.id} fits ${other.id}`).toBeLessThan(0.1);
      }
    }
  });

  it("knows every publisher of the catalogue, and no more: add a new one to PUBLISHERS", () => {
    expect([...PUBLISHERS].sort()).toEqual([...new Set(ROWS.map((row) => owner(row).toLowerCase()))].sort());
  });

  // Names as people's folders have them: [path, kind, the row's repository or null for a model the catalogue lacks].
  const NAMES: [string, string, string | null][] = [
    // The report's wrong matches, and the review's test models.
    ["/models/mistral-7b-instruct-v0.2.Q4_K_M.gguf", "gguf", null],
    ["/models/Mistral-7B-Instruct-v0.3-GGUF/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf", "gguf", null],
    ["/models/phi-2.Q4_K_M.gguf", "gguf", null],
    ["/models/gemma-3-12b-it-Q4_K_M.gguf", "gguf", null],
    ["/models/test/Test-8B-Instruct-Q4_K_M.gguf", "gguf", null],
    ["/models/test/coder-14b-instruct-q4_k_m.gguf", "gguf", null],
    ["/models/test/Model-9B-Q4_K_M.gguf", "gguf", null],
    ["/models/test/tiny-3b-instruct.gguf", "gguf", null],
    // Common families the catalogue does not have, or has in another version or size.
    ["/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", "gguf", null],
    ["/models/Llama-3.2-3B-Instruct-Q8_0.gguf", "gguf", null],
    ["/models/Llama-3.3-8B-Instruct-Q4_K_M.gguf", "gguf", null],
    ["/models/llama-2-7b-chat.Q5_K_M.gguf", "gguf", null],
    ["/models/Mixtral-8x7B-Instruct-v0.1-Q4_K_M.gguf", "gguf", null],
    ["/models/Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf", "gguf", null],
    ["/models/Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf", "gguf", null],
    ["/models/Phi-4-mini-instruct-Q4_K_M.gguf", "gguf", null],
    ["/models/Phi-4-reasoning-plus-Q4_K_M.gguf", "gguf", null],
    ["/models/Phi-3.5-mini-instruct-Q4_K_M.gguf", "gguf", null],
    ["/models/gemma-2-9b-it-Q4_K_M.gguf", "gguf", null],
    ["/models/gemma-4-Q4_K_M.gguf", "gguf", null],
    ["/models/Qwen3-8B-Q4_K_M.gguf", "gguf", null],
    ["/models/Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf", "gguf", null],
    ["/models/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", "gguf", null],
    ["/models/Qwen3.8-27B-abliterated-Q4_K_M.gguf", "gguf", null],
    ["/models/Qwen3.8-27B-abliterated/Qwen3.8-27B.gguf", "gguf", null],
    ["/models/Qwen3.5-122B-A10B-Q4_K_M.gguf", "gguf", null],
    ["/models/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf", "gguf", null],
    ["/models/DeepSeek-V4-Pro-Q4_K_M.gguf", "gguf", null],
    ["/models/GLM-5.1-Air-Q4_K_M.gguf", "gguf", null],
    ["/models/SmolLM3-3B-Q8_0.gguf", "gguf", null],
    ["/models/TinyLlama-1.1B-Chat-v1.0-GGUF/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf", "gguf", null],
    ["/models/granite-4.0-h-small-Q4_K_M.gguf", "gguf", null],
    ["/models/Hermes-4-14B-Q4_K_M.gguf", "gguf", null],
    ["/models/mmproj-Qwen3.8-27B-f16.gguf", "gguf", null],
    ["/models/model.gguf", "gguf", null],
    ["/hub/models--mlx-community--phi-4-mini-instruct-4bit", "mlx", null],
    ["/hub/models--mlx-community--Qwen3-0.6B-4bit", "mlx", null],
    ["/hub/models--huihui-ai--Qwen3.6-27B-abliterated", "hf", null],
    ["/models/flint-7b-Q4_K_M.gguf", "gguf", null],
    // What stands before an underscore is dropped only when it is a publisher.
    ["/models/abliterated_Qwen3.6-27B-Q4_K_M.gguf", "gguf", null],
    ["/models/Ternary_Bonsai-27B-Q1_0.gguf", "gguf", null],
    ["/models/google_gemma-3-12b-it-Q4_K_M.gguf", "gguf", null],
    // No prediction heads in the name: not the row that has them.
    ["/hub/models--mlx-community--Qwen4-35B-A3B-4bit", "mlx", null],
    ["/models/Qwen3.8-Flash-Next-4bit", "mlx", null],
    // The same model under other names: uploader folders, prefixes, quantizations, split files, MLX folders.
    ["/models/lmstudio-community/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf", "gguf", "lmstudio-community/Qwen3.8-27B-GGUF"],
    ["/models/bartowski/Qwen_Qwen3.8-27B-GGUF/Qwen_Qwen3.8-27B-Q8_0.gguf", "gguf", "ggml-org/Qwen3.8-27B-GGUF"],
    ["/models/qwen3.8-27b-q4_k_m.gguf", "gguf", "lmstudio-community/Qwen3.8-27B-GGUF"],
    ["/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", "gguf", "unsloth/Qwen3.6-35B-A3B-MTP-GGUF"],
    ["/models/Qwen3.5-9B-UD-Q4_K_XL.gguf", "gguf", "lmstudio-community/Qwen3.5-9B-GGUF"],
    ["/models/google_gemma-4-31B-it-Q4_K_M.gguf", "gguf", "unsloth/gemma-4-31B-it-GGUF"],
    ["/models/gemma-4-12B-it-qat-q4_0.gguf", "gguf", "google/gemma-4-12B-it-qat-q4_0-gguf"],
    ["/models/gemma-4-E4B-it-Q8_0.gguf", "gguf", "google/gemma-4-E4B-it"],
    ["/models/phi-4-Q4_K_M.gguf", "gguf", "microsoft/phi-4"],
    ["/models/microsoft_phi-4-14B-Q6_K.gguf", "gguf", "microsoft/phi-4"],
    ["/models/Mistral-Nemo-12B-Instruct-2407-Q4_K_M.gguf", "gguf", "mistralai/Mistral-Nemo-Instruct-2407"],
    ["/models/Llama-3.3-70B-Instruct-Q4_K_M-00001-of-00002.gguf", "gguf", "meta-llama/Llama-3.3-70B-Instruct"],
    ["/models/Meta-Llama-3.3-70B-Instruct-i1-GGUF/ggml-model-Q4_K_M.gguf", "gguf", "meta-llama/Llama-3.3-70B-Instruct"],
    ["/models/Qwen2.5-7B-Instruct-GGUF/ggml-model-q4_0.gguf", "gguf", "Qwen/Qwen2.5-7B-Instruct"],
    ["/models/RecursiveSI_flint-Q4_K_M.gguf", "gguf", "bartowski/RecursiveSI_flint-GGUF"],
    ["/models/flint-v1.1-GGUF/flint-Q4_K_M.gguf", "gguf", "ggml-org/Flint-v1.1-GGUF"],
    ["/models/gpt-oss-20b-mxfp4.gguf", "gguf", "ggml-org/gpt-oss-20b-GGUF"],
    ["/models/Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf", "gguf", "bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF"],
    ["/models/LFM3-1.7B-Q8_0.gguf", "gguf", "LiquidAI/LFM3-1.7B-GGUF"],
    ["/models/Qwen3.8-27B-8bit", "mlx", "mlx-community/Qwen3.8-27B-8bit"],
    ["/models/mlx/Llama-3.3-70B-Instruct-4bit", "mlx", "mlx-community/Llama-3.3-70B-Instruct-4bit"],
    ["/hub/models--mlx-community--Qwen3.6-27B-6bit", "mlx", "mlx-community/Qwen3.6-27B-4bit"],
    // publisher_model, as many GGUF files are named.
    ["/models/LiquidAI_LFM2.5-24B-A2B-Q4_K_M.gguf", "gguf", "LiquidAI/LFM2.5-24B-A2B-GGUF"],
    ["/models/LiquidAI_LFM3-1.7B-Q8_0.gguf", "gguf", "LiquidAI/LFM3-1.7B-GGUF"],
    ["/models/MiniMaxAI_MiniMax-M2.7-Q4_K_M.gguf", "gguf", "unsloth/MiniMax-M2.7-GGUF"],
    ["/models/MiniMaxAI_MiniMax-M3-Q4_K_M.gguf", "gguf", "unsloth/MiniMax-M3-GGUF"],
    ["/models/XHToken_Spark-X2.6-4B-Q8_0.gguf", "gguf", "XHToken/Spark-X2.6-4B"],
    ["/models/deepreinforce-ai_Ornith-1.0-9B-Q4_K_M.gguf", "gguf", "deepreinforce-ai/Ornith-1.0-9B-GGUF"],
    ["/models/deepreinforce-ai_Ornith-1.0-35B-Q8_0.gguf", "gguf", "deepreinforce-ai/Ornith-1.0-35B-GGUF"],
    ["/models/moonshotai_Kimi-K2.6-Q4_K_M.gguf", "gguf", "unsloth/Kimi-K2.6-GGUF"],
    ["/models/openbmb_MiniCPM5-15B-A2.5B-Q4_K_M.gguf", "gguf", "openbmb/MiniCPM5-15B-A2.5B-GGUF"],
    ["/models/openbmb_MiniCPM5-2B-Q8_0.gguf", "gguf", "openbmb/MiniCPM5-2B-GGUF"],
    ["/models/ornith-ai_Ornith-1.5-9B-Q4_K_M.gguf", "gguf", "ornith-ai/Ornith-1.5-9B-GGUF"],
    ["/models/ornith-ai_Ornith-1.5-35B-A3B-Q4_K_M.gguf", "gguf", "ornith-ai/Ornith-1.5-35B-A3B-GGUF"],
    ["/models/prism-ml_Bonsai-8B-Q1_0.gguf", "gguf", "prism-ml/Bonsai-8B-gguf"],
    ["/models/prism-ml_Bonsai-27B-Q1_0.gguf", "gguf", "lmstudio-community/Bonsai-27B-GGUF"],
    ["/models/prism-ml_Ternary-Bonsai-2-27B-Q2_0.gguf", "gguf", "prism-ml/Ternary-Bonsai-2-27B-gguf"],
    ["/models/prism-ml_Ternary-Bonsai-2.5-27B-Q2_0.gguf", "gguf", "prism-ml/Ternary-Bonsai-2.5-27B-GGUF"],
    ["/models/velaia_Kolibri-1-Q3_K_M.gguf", "gguf", "bartowski/Kolibri-1-GGUF"],
    ["/models/velaia_Kolibri-1-4bit", "mlx", "velaia/Kolibri-1-MLX-4bit"],
    ["/models/zai-org_GLM-5-Q4_K_M.gguf", "gguf", "zai-org/GLM-5"],
    ["/models/zai-org_GLM-5.1-Q4_K_M.gguf", "gguf", "unsloth/GLM-5.1-GGUF"],
    ["/models/qwen_3.6_27b_q4_k_m.gguf", "gguf", "lmstudio-community/Qwen3.6-27B-GGUF"],
    ["/models/google_gemma-4-12B-it-Q4_K_M.gguf", "gguf", "google/gemma-4-12B-it"],
    ["/models/Nanbeige_Nanbeige4.3-33B-Q4_K_M.gguf", "gguf", "Nanbeige/Nanbeige4.3-33B"],
    // Other packagings.
    ["/models/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf", "gguf", "meta-models/Muse-Glimmer-30B-GGUF"],
    ["/models/Muse-Glimmer-30B-KQuant-Q5_K_M.gguf", "gguf", "meta-models/Muse-Glimmer-30B-GGUF"],
    ["/models/mlx-community/Qwen3.6-27B-4bit-DWQ", "mlx", "mlx-community/Qwen3.6-27B-4bit"],
    ["/hub/models--unsloth--Qwen3.6-27B-bnb-4bit", "hf", "Qwen/Qwen3.6-27B"],
    // With and without prediction heads.
    ["/models/Qwen3.6-27B-Q8_0.gguf", "gguf", "ggml-org/Qwen3.6-27B-GGUF"],
    ["/models/Qwen3.6-27B-MTP-Q4_K_M.gguf", "gguf", "ggml-org/Qwen3.6-27B-MTP-GGUF"],
    ["/models/unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", "gguf", "lmstudio-community/Qwen3.6-35B-A3B-GGUF"],
    ["/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf", "gguf", "unsloth/Qwen3.6-35B-A3B-MTP-GGUF"],
    ["/models/Qwen3.8-27B-MTPLX", "mlx", "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"],
    ["C:\\Users\\me\\models\\unsloth\\Qwen3.6-35B-A3B-MTP-GGUF\\Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", "gguf", "unsloth/Qwen3.6-35B-A3B-MTP-GGUF"],
    ["C:\\Users\\me\\models\\Qwen3.5-9B-GGUF\\Qwen3.5-9B-Q4_K_M.gguf", "gguf", "lmstudio-community/Qwen3.5-9B-GGUF"],
    ["C:\\Users\\me\\.cache\\huggingface\\hub\\models--unsloth--GLM-5.1-GGUF\\snapshots\\abc", "gguf", "unsloth/GLM-5.1-GGUF"],
  ];

  it.each(NAMES)("%s (%s) is %s", (path, kind, repo) => {
    expect(matched(path, kind)).toBe(repo);
  });

  it("an MLX folder is not offered as a GGUF row's file, nor the other way round", () => {
    const row = (repo: string) => ROWS.find((entry) => entry.repo === repo)!;
    const mlx = item("/models/Qwen3.8-27B-4bit", "mlx");
    const gguf = item("/models/Qwen3.8-27B-Q4_K_M.gguf", "gguf");
    expect(findLibraryItemForVariant([mlx], row("lmstudio-community/Qwen3.8-27B-GGUF"))).toBeNull();
    expect(findLibraryItemForVariant([gguf], row("mlx-community/Qwen3.8-27B-4bit"))).toBeNull();
    expect(findLibraryItemForVariant([mlx, gguf], row("lmstudio-community/Qwen3.8-27B-GGUF"))).toBe(gguf);
  });
});
