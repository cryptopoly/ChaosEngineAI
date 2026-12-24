import type { DownloadStatus } from "../../../api";
import type { HubSearchState } from "../../../hooks/useHubSearch";
import type { HubModel, HubQuant, HubRepoDetail, LibraryItem, ModelFamily, ModelVariant } from "../../../types";

export function makeChatVariant(overrides: Partial<ModelVariant> = {}): ModelVariant {
  return {
    id: "mlx-community/Qwen3-4B-4bit",
    familyId: "qwen-3",
    name: "Qwen3 4B 4-bit",
    repo: "mlx-community/Qwen3-4B-4bit",
    link: "https://huggingface.co/mlx-community/Qwen3-4B-4bit",
    paramsB: 4,
    sizeGb: 2.3,
    format: "MLX",
    quantization: "4-bit",
    capabilities: ["chat", "reasoning"],
    note: "Small reasoning model.",
    contextWindow: "32K",
    estimatedMemoryGb: 3.1,
    estimatedCompressedMemoryGb: 2.1,
    availableLocally: false,
    launchMode: "direct",
    backend: "mlx",
    releaseDate: "2025-04-29",
    ...overrides,
  };
}

export function makeChatFamily(overrides: Partial<ModelFamily> = {}, variants?: ModelVariant[]): ModelFamily {
  const list = variants ?? [makeChatVariant()];
  return {
    id: "qwen-3",
    name: "Qwen3",
    provider: "Qwen",
    headline: "Hybrid reasoning family.",
    summary: "Dense and MoE models.",
    description: "Qwen3 family.",
    updatedLabel: "Updated Apr 2025",
    popularityLabel: "1M downloads",
    likesLabel: "2k likes",
    badges: [],
    capabilities: ["chat", "reasoning"],
    defaultVariantId: list[0]?.id ?? "",
    variants: list,
    readme: ["First readme line.", "Second readme line.", "Third line not shown."],
    ...overrides,
  };
}

export function makeLibraryItem(overrides: Partial<LibraryItem> = {}): LibraryItem {
  return {
    name: "mlx-community/Qwen3-4B-4bit",
    path: "/Users/me/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-4bit",
    format: "MLX",
    sourceKind: "HF cache",
    quantization: "4-bit",
    backend: "mlx",
    modelType: "text",
    sizeGb: 2.3,
    lastModified: "2026-04-16 17:00",
    actions: [],
    directoryLabel: "Hugging Face cache",
    broken: false,
    brokenReason: null,
    ...overrides,
  };
}

export function makeHubModel(overrides: Partial<HubModel> = {}): HubModel {
  return {
    repo: "zai-org/GLM-4.7-Flash",
    name: "GLM-4.7-Flash",
    provider: "zai-org",
    link: "https://huggingface.co/zai-org/GLM-4.7-Flash",
    format: "GGUF",
    kind: "quantized",
    downloads: 729180,
    likes: 1665,
    trendingScore: 3,
    lastModified: "2026-04-16T10:00:00Z",
    createdAt: "2026-01-02T10:00:00Z",
    pipelineTag: "text-generation",
    tags: ["gguf"],
    baseModel: "zai-org/GLM-4.7-Flash",
    license: "mit",
    architecture: "glm4_moe_lite",
    contextLength: 131072,
    paramsB: 30,
    gated: false,
    availableLocally: false,
    ...overrides,
  };
}

export function makeHubQuant(overrides: Partial<HubQuant> = {}): HubQuant {
  return {
    file: "glm-Q4_K_M.gguf",
    label: "Q4_K_M",
    bytes: 18_000_000_000,
    downloadBytes: 19_000_000_000,
    parts: 1,
    projector: null,
    drafters: [],
    downloaded: false,
    fit: { status: "fits", needGb: 20.4, usableGb: 23.9, headroomPct: 15, reason: "Weights 18 GB", basis: "estimated" },
    ...overrides,
  };
}

export function makeHubDetail(overrides: Partial<HubRepoDetail> = {}): HubRepoDetail {
  const model = makeHubModel();
  const quant = makeHubQuant();
  return {
    repo: model.repo,
    info: model,
    quants: [quant],
    whole: null,
    best: quant.file,
    picked: null,
    files: [{ path: quant.file, sizeBytes: quant.bytes }],
    error: null,
    ...overrides,
  };
}

export function makeHubState(overrides: Partial<HubSearchState> = {}): HubSearchState {
  return {
    results: [],
    query: "",
    loading: false,
    loadingMore: false,
    hasMore: false,
    exact: false,
    leftOut: 0,
    error: null,
    sort: "best",
    setSort: () => {},
    kind: "all",
    setKind: () => {},
    runs: "all",
    setRuns: () => {},
    loadMore: () => {},
    retry: () => {},
    details: {},
    loadDetail: () => {},
    readmes: {},
    loadReadme: () => {},
    picked: {},
    pick: () => {},
    ...overrides,
  };
}

export function transfer(repo: string, state: DownloadStatus["state"], overrides: Partial<DownloadStatus> = {}): DownloadStatus {
  return { repo, state, progress: 0.42, downloadedGb: 1, totalGb: 2.3, error: null, ...overrides };
}

export const MAC = { platform: "Darwin", arch: "arm64", gpuVramTotalGb: null };
export const WINDOWS_CUDA = { platform: "Windows", arch: "x86_64", gpuVramTotalGb: 24 };
