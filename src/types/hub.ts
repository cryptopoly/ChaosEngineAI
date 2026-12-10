/** Hugging Face reads for the Chat Models search (``routes/model_hub.py``). */

export type HubKind = "quantized" | "uncensored" | "finetune" | "original" | "adapter";

/** How the Hub orders results; ``smallest`` orders the loaded page by the smallest size that fits. */
export type HubSort = "best" | "downloads" | "likes" | "trending" | "updated" | "newest" | "smallest";

export interface HubError {
  kind: "offline" | "rate_limited" | "not_found" | "gated" | "error";
  message: string;
  retryAfter: number | null;
}

export interface HubModel {
  repo: string;
  name: string;
  provider: string;
  link: string;
  format: string;
  kind: HubKind;
  downloads: number;
  likes: number;
  trendingScore: number;
  lastModified: string | null;
  createdAt: string | null;
  pipelineTag: string | null;
  tags: string[];
  baseModel: string | null;
  license: string | null;
  architecture: string | null;
  contextLength: number | null;
  paramsB: number | null;
  gated: boolean;
  availableLocally?: boolean;
}

export interface HubSearchResponse {
  results: HubModel[];
  nextCursor: string | null;
  /** The query was a repo id or link, and this is that repo. */
  exact: boolean;
  error: HubError | null;
}

export interface HubSideFile {
  file: string;
  bytes: number;
}

/** One size of a GGUF repo: every part of one quant. */
export interface HubQuant {
  /** The first part, which names the quant in a download request. */
  file: string;
  label: string;
  bytes: number;
  /** With the vision projector and drafters that come with it. */
  downloadBytes: number;
  parts: number;
  projector: HubSideFile | null;
  drafters: HubSideFile[];
  downloaded: boolean;
  /** Read with ``readFit``. */
  fit: unknown;
}

export interface HubRepoDetail {
  repo: string;
  info: HubModel | null;
  quants: HubQuant[];
  /** Repos downloaded as a whole (MLX, safetensors). */
  whole?: { bytes: number; downloaded: boolean; fit: unknown } | null;
  best: string | null;
  picked?: string | null;
  files: Array<{ path: string; sizeBytes: number }>;
  error: HubError | null;
}

export interface HubReadme {
  repo: string;
  markdown: string;
  truncated: boolean;
  error: HubError | null;
}

export interface HubFile {
  path: string;
  sizeBytes: number;
  sizeGb: number;
  kind: "weight" | "vision_projector" | "config" | "tokenizer" | "readme" | "template" | "other";
}

export interface HubFileListResponse {
  repo: string;
  files: HubFile[];
  totalSizeBytes: number;
  totalSizeGb: number;
  license: string | null;
  tags: string[];
  pipelineTag: string | null;
  lastModified: string | null;
  warning?: string | null;
}
