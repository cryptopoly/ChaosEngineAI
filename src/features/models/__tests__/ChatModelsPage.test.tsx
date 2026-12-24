import { renderToStaticMarkup } from "react-dom/server";
import i18next from "i18next";
import { describe, expect, it, vi } from "vitest";
import type { DownloadStatus } from "../../../api";
import type { HubModel, LibraryItem, ModelFamily, ModelVariant } from "../../../types";
import { buildChatEntries, type ChatModelEntry } from "../../../components/models/adapters/chat";
import { resolveModelStatus, sortModelRows, type ModelRow } from "../../../components/models";
import {
  MAC,
  WINDOWS_CUDA,
  makeChatFamily,
  makeChatVariant,
  makeHubDetail,
  makeHubModel,
  makeHubQuant,
  makeHubState,
  makeLibraryItem,
} from "../../../components/models/__tests__/chatFixtures";
import { ChatModelsPage, chatLaunchActions, chatSortOptions, type ChatModelsPageProps } from "../ChatModelsPage";
import { HubReadmeText } from "../hub/HubReadme";
import { HubRepoPanel } from "../hub/HubRepoPanel";
import { downloadFileFor, filterHubModels, hubLaunchKey, orderHubModels, smallestFitBytes, type HubRowFilter } from "../hub/hubData";

const t = i18next.getFixedT("en", "library");

function render(overrides: Partial<ChatModelsPageProps> = {}): string {
  const props: ChatModelsPageProps = {
    families: [],
    library: [],
    activeDownloads: {},
    scan: { status: "ready", folders: [], onRescan: async () => undefined },
    searchInput: "",
    onSearchInputChange: vi.fn(),
    hub: makeHubState(),
    capFilter: null,
    onCapFilterChange: vi.fn(),
    formatFilter: null,
    onFormatFilterChange: vi.fn(),
    accelFilter: null,
    onAccelFilterChange: vi.fn(),
    backendFilter: null,
    onBackendFilterChange: vi.fn(),
    sort: "release",
    sortDir: "desc",
    onSortChange: vi.fn(),
    availability: "all",
    onAvailabilityChange: vi.fn(),
    accelCompat: { dflashModels: [], mtplxModels: [], tensorfoldModels: [], turboInstalled: false, turboquantMlxAvailable: false, appleSilicon: true },
    hostSystem: MAC,
    enabledDirectoryCount: 2,
    fileRevealLabel: "Show in Finder",
    onDownloadModel: vi.fn(),
    onCancelModelDownload: vi.fn(),
    onDeleteModelDownload: vi.fn(),
    onDeleteModel: vi.fn(),
    onPrepareCatalogConversion: vi.fn(),
    onOpenModelSelector: vi.fn(),
    onOpenFamilyDetails: vi.fn(),
    onOpenExternalUrl: vi.fn(),
    onRevealPath: vi.fn(),
    ...overrides,
  };
  return renderToStaticMarkup(<ChatModelsPage {...props} />);
}

/** The markup of one row, found by its data-model-id. */
function rowMarkup(markup: string, id: string): string {
  const start = markup.indexOf(`data-model-id="${id}"`);
  expect(start, `row ${id} not rendered`).toBeGreaterThan(-1);
  const next = markup.indexOf("data-model-id=", start + 1);
  const hub = markup.indexOf("hub-section", start);
  const ends = [next, hub].filter((index) => index > -1);
  return markup.slice(start, ends.length ? Math.min(...ends) : undefined);
}

// ── Fixtures from the old Discover tests ────────────────────────────────

function coderVariant(overrides: Partial<ModelVariant> = {}): ModelVariant {
  return makeChatVariant({
    id: "Qwen/Qwen3-Coder-Next-FP8",
    familyId: "qwen3-coder",
    name: "Qwen3 Coder Next FP8",
    repo: "Qwen/Qwen3-Coder-Next-FP8",
    link: "https://huggingface.co/Qwen/Qwen3-Coder-Next-FP8",
    paramsB: 75,
    sizeGb: 74.9,
    format: "Transformers",
    quantization: "FP8",
    capabilities: ["coding", "agents", "tool-use"],
    note: "Official FP8 repo.",
    contextWindow: "256K",
    estimatedMemoryGb: 60.0,
    estimatedCompressedMemoryGb: 40.0,
    launchMode: "convert",
    backend: "mlx",
    ...overrides,
  });
}

function coderFamily(variant: ModelVariant): ModelFamily {
  return makeChatFamily(
    {
      id: "qwen3-coder",
      name: "Qwen3 Coder",
      headline: "Code-specialised Qwen3 with strong agentic support.",
      capabilities: ["coding", "agents", "tool-use"],
      readme: ["Official Next repos replace older provisional placeholders."],
    },
    [variant],
  );
}

function renderCatalogDownload(download: DownloadStatus, extra: Partial<ChatModelsPageProps> = {}): string {
  const variant = coderVariant();
  return render({ families: [coderFamily(variant)], activeDownloads: { [variant.repo]: download }, ...extra });
}

const glm = makeHubModel();

describe("ChatModelsPage: catalog rows (old Discover tests)", () => {
  it("shows a preparing label instead of a misleading 0% download state", () => {
    const markup = renderCatalogDownload({ repo: "Qwen/Qwen3-Coder-Next-FP8", state: "downloading", progress: 0, downloadedGb: 0, totalGb: 74.9, error: null });
    expect(markup).toContain("Preparing download...");
    expect(markup).not.toContain("Downloading 0%");
  });

  it("renders inline failed-download details with retry actions", () => {
    const markup = renderCatalogDownload({
      repo: "Qwen/Qwen3-Coder-Next-FP8",
      state: "failed",
      progress: 0,
      downloadedGb: 0,
      totalGb: 74.9,
      error: "Qwen/Qwen3-Coder-Next-FP8 was not found on Hugging Face.",
    });
    const row = rowMarkup(markup, "catalog:Qwen/Qwen3-Coder-Next-FP8");
    expect(row).toContain("Qwen/Qwen3-Coder-Next-FP8 was not found on Hugging Face.");
    expect(row).toContain('aria-label="Retry download: ');
    expect(row).toContain('aria-label="Delete download"');
  });

  it("shows in-flight progress on a collapsed row", () => {
    const markup = renderCatalogDownload({ repo: "Qwen/Qwen3-Coder-Next-FP8", state: "downloading", progress: 0.42, downloadedGb: 31, totalGb: 74.9, error: null });
    const row = rowMarkup(markup, "catalog:Qwen/Qwen3-Coder-Next-FP8");
    expect(row).toContain("Downloading 42%");
    expect(row).toContain('aria-label="Pause download: ');
    expect(row).not.toContain("models-card__detail");
  });

  it("lists available models from the catalog with a Download button", () => {
    const variant = coderVariant();
    const row = rowMarkup(render({ families: [coderFamily(variant)] }), `catalog:${variant.id}`);
    expect(row).toContain('aria-label="Download model: ');
    expect(row).toContain('data-status="available"');
  });
});

describe("ChatModelsPage: fit verdict (R14)", () => {
  function renderFit(variant: ModelVariant, availableMemoryGb: number | null): string {
    return rowMarkup(render({ families: [coderFamily(variant)], availableMemoryGb }), `catalog:${variant.id}`);
  }

  it("shows the backend fit verdict instead of the free-RAM guess", () => {
    const variant = {
      ...coderVariant({ estimatedMemoryGb: 60 }),
      fit: { status: "tight", needGb: 44, usableGb: 51.8, headroomPct: 15, reason: "Weights 40 GB + 4 GB cache", basis: "estimated" },
    } as ModelVariant;
    // 60 GB against 16 GB free would be "Too big" by the old guess.
    const row = renderFit(variant, 16);
    expect(row).toContain("fit-badge--tight");
    expect(row).toContain("Weights 40 GB + 4 GB cache");
    expect(row).not.toContain("memory-fit-badge--over");
  });

  it("falls back to the free-RAM guess when the backend sends no verdict", () => {
    const row = renderFit(coderVariant({ estimatedMemoryGb: 60 }), 16);
    expect(row).toContain("memory-fit-badge--over");
    expect(row).not.toContain('class="fit-badge ');
  });

  it("marks the family's best fit with the chat explanation", () => {
    const variant = coderVariant();
    const family = { ...coderFamily(variant), bestFitVariantId: variant.id } as ModelFamily;
    const row = rowMarkup(render({ families: [family] }), `catalog:${variant.id}`);
    expect(row).toContain("best-fit-ribbon");
    expect(row).toContain("among sizes released together, the largest that fits");
  });

  it("marks the chat model recommended to lead a film on its collapsed row, with the reason as its tooltip", () => {
    const pick = {
      job: "film-lead" as const, pick: "best" as const, id: "x", name: "X", reason: "It led a whole test film by itself here.",
      thin: false, tight: false, installed: false, sizeGb: 20, gated: false, seconds: null, licence: null,
    };
    const variant = { ...coderVariant(), advice: [pick] } as ModelVariant;
    const row = rowMarkup(render({ families: [coderFamily(variant)] }), `catalog:${variant.id}`);
    expect(row).toMatch(/<span class="badge accent models-film-lead" title="It led a whole test film by itself here\." data-film-lead="">Recommended to lead a film<\/span>/);
    expect(rowMarkup(render({ families: [coderFamily(coderVariant())] }), `catalog:${variant.id}`)).not.toContain("data-film-lead");
  });
});

describe("ChatModelsPage: Hugging Face in the same table", () => {
  const unrelated = coderFamily(coderVariant());
  const answered = (overrides: Parameters<typeof makeHubState>[0] = {}) => makeHubState({ results: [glm], query: "glm", ...overrides });

  it("lists results in the table even when no catalog or local model matches", () => {
    const markup = render({ families: [unrelated], searchInput: "glm", hub: answered() });
    expect(markup).toContain("media-model-table");
    expect(markup).toContain('data-model-id="hub:zai-org/GLM-4.7-Flash"');
    expect(markup).toContain("Best size");
    expect(markup).not.toContain('data-testid="hub-section-local"');
    expect(markup).not.toContain("No models match");
  });

  it("is the plain catalogue table while the search is empty", () => {
    const markup = render({ families: [unrelated], hub: answered() });
    expect(markup).not.toContain("hub-section");
    expect(markup).not.toContain("Best size");
    expect(markup).toContain(">RAM</button>");
  });

  it("puts installed and catalogue matches first and merges a repo that is already a catalogue row", () => {
    const variant = makeChatVariant({ id: "glm-flash", name: "GLM 4.7 Flash", repo: glm.repo, format: "GGUF", backend: "llama.cpp" });
    const other = makeHubModel({ repo: "unsloth/GLM-4.7-Flash-GGUF", name: "GLM-4.7-Flash-GGUF", provider: "unsloth" });
    const markup = render({
      families: [makeChatFamily({}, [variant])],
      hostSystem: WINDOWS_CUDA,
      searchInput: "glm",
      hub: answered({ results: [glm, other] }),
    });
    expect(markup).not.toContain(`data-model-id="hub:${glm.repo}"`);
    const local = markup.indexOf('data-testid="hub-section-local"');
    const catalogue = markup.indexOf('data-model-id="catalog:glm-flash"');
    const section = markup.indexOf('data-testid="hub-section-hub"');
    const hubRow = markup.indexOf(`data-model-id="hub:${other.repo}"`);
    expect(local).toBeLessThan(catalogue);
    expect(catalogue).toBeLessThan(section);
    expect(section).toBeLessThan(hubRow);
    // The merged row carries the Hub's figures.
    expect(rowMarkup(markup, "catalog:glm-flash")).toContain("729.2K");
  });

  it("shows the picked quant's size and fit on a row and downloads it by name", () => {
    const markup = render({ families: [], searchInput: "glm", hub: answered({ details: { [glm.repo]: makeHubDetail() } }) });
    const row = rowMarkup(markup, `hub:${glm.repo}`);
    expect(row).toContain("Q4_K_M");
    expect(row).toContain("18.0 GB");
    expect(row).toContain("fit-badge--fits");
    expect(row).toContain('aria-label="Download Q4_K_M: ');
  });

  it("moves a repo that is downloading up to the rows on this PC, with its progress", () => {
    const markup = render({
      searchInput: "glm",
      hub: answered(),
      activeDownloads: { [glm.repo]: { repo: glm.repo, state: "downloading", progress: 0.17, downloadedGb: 3.2, totalGb: 19, error: null } },
    });
    expect(rowMarkup(markup, `library:download://${glm.repo}`)).toContain("Downloading 17%");
    expect(markup).not.toContain(`data-model-id="hub:${glm.repo}"`);
  });

  it("says what happened when the Hub cannot be reached and keeps the local rows", () => {
    const variant = coderVariant();
    const markup = render({
      families: [coderFamily(variant)],
      searchInput: "coder",
      hub: makeHubState({ query: "coder", error: { kind: "offline", message: "Hugging Face could not be reached.", retryAfter: null } }),
    });
    expect(markup).toContain("Hugging Face could not be reached.");
    expect(markup).toContain("Installed and catalogue models are still listed above.");
    expect(markup).toContain(`data-model-id="catalog:${variant.id}"`);
  });

  it("says that Hugging Face has nothing only when nothing was left out", () => {
    const none = "Hugging Face has no language model for this search.";
    expect(render({ searchInput: "zzz", hub: makeHubState({ query: "zzz" }) })).toContain(none);
    const markup = render({ searchInput: "zzz", hub: makeHubState({ query: "zzz", leftOut: 40, hasMore: true }) });
    expect(markup).not.toContain(none);
    expect(markup).toContain("40 repositories read so far, none of them a language model with every word of this search.");
  });

  it("puts a model that is called what was typed above one whose description mentions it", () => {
    const large = makeChatVariant({ id: "large", name: "Large 70B", repo: "a/Large-70B" });
    const tiny = makeChatVariant({ id: "small", name: "Tiny 1B", repo: "a/Tiny-1B" });
    const markup = render({
      families: [
        makeChatFamily({ id: "large", description: "Not one of the tiny ones." }, [large]),
        makeChatFamily({ id: "small", description: "" }, [tiny]),
      ],
      searchInput: "tin",
      hub: makeHubState({ query: "tin" }),
    });
    expect(markup.indexOf('data-model-id="catalog:small"')).toBeGreaterThan(-1);
    expect(markup.indexOf('data-model-id="catalog:large"')).toBeGreaterThan(markup.indexOf('data-model-id="catalog:small"'));
  });

  it("hides Hub rows under a filter Hugging Face has no facts for", () => {
    const markup = render({ searchInput: "glm", hub: answered(), capFilter: "coding" });
    expect(markup).not.toContain(`data-model-id="hub:${glm.repo}"`);
    expect(markup).toContain("Hidden while a capability, backend or acceleration filter is on");
  });

  it("opens a pasted repo's row", () => {
    const markup = render({ searchInput: glm.repo, hub: answered({ exact: true }) });
    expect(rowMarkup(markup, `hub:${glm.repo}`)).toContain('data-hub-repo="zai-org/GLM-4.7-Flash"');
  });

  it("no longer has a separate Run from Hugging Face box", () => {
    expect(render({ families: [unrelated] })).not.toContain("Run from Hugging Face");
  });

  it("preselects the hub model's own files in the launch modal (R3)", () => {
    const local = makeLibraryItem({ name: "zai-org/GLM-4.7-Flash", path: "/cache/hub/models--zai-org--GLM-4.7-Flash", format: "MLX" });
    expect(hubLaunchKey(glm, [local], [])).toBe(`library:${local.path}`);
    const variant = makeChatVariant({ id: "glm-flash", repo: glm.repo });
    expect(hubLaunchKey(glm, [], [makeChatFamily({}, [variant])])).toBe("catalog:glm-flash");
    expect(hubLaunchKey(glm, [], [])).toBeUndefined();
  });
});

describe("Hugging Face rows: filters and the one order made here", () => {
  const filter: HubRowFilter = { kind: "all", runs: "all", format: null, availability: "all", catalogueOnly: false, merged: new Set<string>() };
  const mlx = makeHubModel({ repo: "org/mlx", format: "MLX", kind: "quantized" });
  const uncensored = makeHubModel({ repo: "org/uncensored", kind: "uncensored" });
  const huge = makeHubModel({ repo: "org/huge" });
  const small = makeHubModel({ repo: "org/small" });
  const tooBig = makeHubQuant({ fit: { status: "wont-fit", needGb: 300, usableGb: 23.9, headroomPct: -1000, reason: null, basis: "estimated" } });
  const details = {
    "org/huge": makeHubDetail({ repo: "org/huge", quants: [tooBig] }),
    "org/small": makeHubDetail({ repo: "org/small", quants: [makeHubQuant({ bytes: 4e9 }), makeHubQuant({ file: "b.gguf", bytes: 9e9 })] }),
  };
  const host = { appleSilicon: false, nvidia: true };
  const names = (list: HubModel[]) => list.map((model) => model.repo);
  const run = (overrides: Partial<HubRowFilter>) =>
    names(filterHubModels([mlx, uncensored, huge, small], { ...filter, ...overrides }, details, host, () => "available"));

  it("keeps what runs on this PC: the format first, then the fit once sizes are known", () => {
    expect(run({ runs: "runs" })).toEqual(["org/uncensored", "org/small"]);
    expect(run({ kind: "uncensored" })).toEqual(["org/uncensored"]);
    expect(run({ format: "MLX" })).toEqual(["org/mlx"]);
    expect(run({ availability: "installed" })).toEqual([]);
    expect(run({ merged: new Set(["org/small"]) })).not.toContain("org/small");
  });

  it("orders by the smallest size that fits, unknown ones last, and leaves the Hub's orders alone", () => {
    expect(smallestFitBytes(details["org/small"])).toBe(4e9);
    expect(smallestFitBytes(details["org/huge"])).toBeNull();
    const list = [uncensored, huge, small];
    expect(names(orderHubModels(list, "smallest", details))).toEqual(["org/small", "org/uncensored", "org/huge"]);
    expect(names(orderHubModels(list, "downloads", details))).toEqual(names(list));
  });

  it("a stopped download resumes its own files unless another size was picked since", () => {
    expect(downloadFileFor("available", "q4.gguf", undefined, undefined)).toBe("q4.gguf");
    expect(downloadFileFor("paused", "q4.gguf", undefined, "q8.gguf")).toBeUndefined();
    expect(downloadFileFor("failed", "q8.gguf", "q8.gguf", "q8.gguf")).toBeUndefined();
    // Refused for disk space, then a smaller size picked: that one starts, not the refused one again.
    expect(downloadFileFor("failed", "q2.gguf", "q2.gguf", "q8.gguf")).toBe("q2.gguf");
  });
});

describe("an open Hugging Face repository", () => {
  const props = {
    repo: glm.repo,
    link: glm.link,
    model: glm,
    picked: undefined,
    onPick: vi.fn(),
    onLoadDetail: vi.fn(),
    readme: { repo: glm.repo, markdown: "# GLM", truncated: false, error: null },
    onLoadReadme: vi.fn(),
    download: undefined,
    onDownload: vi.fn(),
    onOpenExternalUrl: vi.fn(),
  };
  const parts = [1, 2].map((part) => `UD-Q4/glm-0000${part}-of-00002.gguf`);
  const detail = makeHubDetail({
    quants: [
      makeHubQuant({ file: parts[0], label: "UD-Q4", parts: 2, projector: { file: "mmproj-F16.gguf", bytes: 1e9 } }),
      makeHubQuant({ file: "glm-Q8.gguf", label: "Q8_0", bytes: 32e9 }),
    ],
    best: parts[0],
    files: [...parts, "glm-Q8.gguf", "mmproj-F16.gguf", "mmproj-BF16.gguf"].map((path) => ({ path, sizeBytes: 1e9 })),
  });

  it("offers the sizes with what a download fetches", () => {
    const markup = renderToStaticMarkup(<HubRepoPanel {...props} detail={detail} />);
    expect(markup).toContain("Pick a size");
    expect(markup).toContain('data-quant="Q8_0"');
    expect(markup).toContain("Download UD-Q4 · 19.0 GB");
    expect(markup).toContain("not the whole repository");
    expect(markup).toContain("one vision projector");
    expect(markup).toContain("<h1>GLM</h1>");
  });

  it("marks in Files what will be downloaded: every part and the one projector", () => {
    const markup = renderToStaticMarkup(<HubRepoPanel {...props} detail={detail} defaultTab="files" />);
    const chosen = [...markup.matchAll(/<li class="is-chosen"><code>([^<]+)<\/code>/g)].map((match) => match[1]);
    expect(chosen).toEqual([...parts, "mmproj-F16.gguf"]);
  });

  it("renders a model card without raw HTML, pictures or links that open by themselves", () => {
    const markup = renderToStaticMarkup(
      <HubReadmeText
        markdown={'Hello <script>x()</script><img src="https://t.example/p.png">\n\n![badge](https://t.example/b.png) [site](https://example.org) [bad](javascript:alert(1))'}
        onOpenExternalUrl={vi.fn()}
      />,
    );
    expect(markup).not.toContain("<script");
    expect(markup).not.toContain("<img");
    expect(markup).not.toContain("t.example");
    expect(markup).not.toContain("<a ");
    expect(markup).not.toContain("javascript:");
    expect(markup).toContain('title="https://example.org"');
    expect(markup).toContain("[badge]");
  });

  it("leaves out a pasted picture's file type and names a note in plain words (SC-20)", () => {
    const markup = renderToStaticMarkup(
      <HubReadmeText
        markdown={"![image/png](https://t.example/a.png) ![chart.webp](https://t.example/b.webp) ![Speed by size](https://t.example/c.png)\n\n> [!IMPORTANT]\n> Use the newest build.\n\n> [!Tip] inline"}
        onOpenExternalUrl={vi.fn()}
      />,
    );
    expect(markup).not.toContain("image/png");
    expect(markup).not.toContain("chart.webp");
    expect(markup).toContain("[Speed by size]");
    expect(markup).not.toContain("[!IMPORTANT]");
    expect(markup.replace(/\s+/g, " ")).toContain("<p><strong>Important</strong></p> <p>Use the newest build.</p>");
  });

  it("says why a size is not for this computer and makes its button the second choice (SC-13)", () => {
    const bad = { status: "wont-fit" as const, needGb: 41.6, usableGb: 22, headroomPct: -89, reason: "Weights 38 GB", basis: "estimated" as const };
    const big = makeHubDetail({ quants: [makeHubQuant({ fit: bad })] });
    const markup = renderToStaticMarkup(<HubRepoPanel {...props} detail={big} />);
    expect(markup).toMatch(/class="secondary-button" data-testid="hub-download-quant"/);
    expect(markup).toMatch(/<p class="hub-panel__unfit">Won(&#x27;|')t fit\. Weights 38 GB Needs about 42 GB of 22 GB usable/);
    const other = { ...bad, status: "unknown" as const, needGb: null, headroomPct: null, reason: "MLX models run only on a Mac with Apple Silicon." };
    const whole = renderToStaticMarkup(
      <HubRepoPanel {...props} detail={makeHubDetail({ quants: [], best: null, whole: { bytes: 6.2e9, downloaded: false, fit: other } })} />,
    );
    expect(whole).toMatch(/<p class="hub-panel__unfit">Not for this machine\. MLX models run only on a Mac with Apple Silicon\.<\/p>/);
    expect(whole).toMatch(/<button type="button" class="secondary-button">Download · 6\.2 GB/);
    const fits = renderToStaticMarkup(<HubRepoPanel {...props} detail={detail} />);
    expect(fits).toMatch(/class="primary-button" data-testid="hub-download-quant"/);
    expect(fits).not.toContain("hub-panel__unfit");
  });
});

// ── Fixtures from the old My Models tests ───────────────────────────────

function bf16Variant(overrides: Partial<ModelVariant> = {}): ModelVariant {
  return makeChatVariant({
    id: "Qwen/Qwen3.6-35B-A3B",
    familyId: "qwen-3-6",
    name: "Qwen3.6 35B A3B",
    repo: "Qwen/Qwen3.6-35B-A3B",
    link: "https://huggingface.co/Qwen/Qwen3.6-35B-A3B",
    paramsB: 35,
    sizeGb: 67,
    format: "Transformers",
    quantization: "BF16",
    capabilities: ["reasoning", "coding", "vision", "agents"],
    note: "Hybrid reasoning checkpoint.",
    contextWindow: "262K",
    estimatedMemoryGb: 30.3,
    estimatedCompressedMemoryGb: 20.6,
    launchMode: "convert",
    backend: "mlx",
    ...overrides,
  });
}

function hfCacheItem(overrides: Partial<LibraryItem> = {}): LibraryItem {
  return makeLibraryItem({
    name: "Qwen/Qwen3.6-35B-A3B",
    path: "/Users/me/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B",
    format: "HF cache",
    sourceKind: "HF cache",
    quantization: "BF16",
    backend: "mlx",
    sizeGb: 4.7,
    broken: true,
    brokenReason: "No .gguf, .safetensors, or pytorch weights found in HF cache entry",
    ...overrides,
  });
}

function renderLocal(item: LibraryItem, variant: ModelVariant, activeDownloads: Record<string, DownloadStatus> = {}): string {
  const markup = render({ families: [makeChatFamily({ id: variant.familyId }, [variant])], library: [item], activeDownloads });
  return rowMarkup(markup, `catalog:${variant.id}`);
}

describe("ChatModelsPage: local files (old My Models tests)", () => {
  it("shows resumable progress for partial HF cache entries before a download resumes", () => {
    const row = renderLocal(
      hfCacheItem({ sizeGb: 23.9, brokenReason: "Hugging Face download is incomplete: partial blob files are still present." }),
      bf16Variant({ sizeGb: 67 }),
    );
    expect(row).toContain("Paused 36%");
    expect(row).toContain("23.9 / 67.0 GB downloaded.");
    expect(row).toContain('aria-label="Resume download: ');
    expect(row).toContain('aria-label="Delete download"');
    expect(row).not.toContain("BROKEN");
  });

  it("shows active download progress instead of a broken badge for partial HF cache entries", () => {
    const row = renderLocal(hfCacheItem(), bf16Variant(), {
      "Qwen/Qwen3.6-35B-A3B": { repo: "Qwen/Qwen3.6-35B-A3B", state: "downloading", progress: 0.125, downloadedGb: 8.4, totalGb: 66.99, error: null },
    });
    expect(row).toContain("Downloading 13%");
    expect(row).toContain("8.4 / 67.0 GB downloaded.");
    expect(row).toContain('aria-label="Pause download: ');
    expect(row).toContain('aria-label="Cancel download"');
    expect(row).not.toContain("BROKEN");
    expect(row).not.toContain("No .gguf, .safetensors, or pytorch weights found");
  });

  it("still shows the broken badge when there is no active download for the HF cache entry", () => {
    const row = renderLocal(hfCacheItem(), bf16Variant());
    expect(row).toContain("BROKEN");
    expect(row).toContain("No .gguf, .safetensors, or pytorch weights found in HF cache entry");
    expect(row).toContain('aria-label="Retry download: ');
    expect(row).toContain('aria-label="Delete download"');
    expect(row).not.toContain('aria-label="Delete model"');
    expect(row).not.toContain("Chat in a new thread");
    expect(row).not.toContain("Load for server");
  });

  it("deletes a broken folder outside the model cache as a model: it is no download of a repository", () => {
    const row = renderLocal(hfCacheItem({ sourceKind: "Directory", path: "/models/Qwen/Qwen3.6-35B-A3B" }), bf16Variant());
    expect(row).toContain("BROKEN");
    expect(row).toContain('aria-label="Delete model"');
    expect(row).not.toContain('aria-label="Delete download"');
  });

  it("says how much of which size has arrived, in one sentence", () => {
    const repo = "org/hub-only-model";
    const row = (totalGb: number | null, downloadedGb = 0.1) => rowMarkup(render({
      activeDownloads: { [repo]: { repo, state: "cancelled", progress: 0.2, downloadedGb, totalGb, error: null, file: "m-F16.gguf", label: "F16" } },
    }), `library:download://${repo}`);
    expect(row(0.4)).toContain(">F16 · 0.1 / 0.4 GB downloaded.</small>");
    expect(row(null)).toContain(">F16 · 0.1 GB downloaded</small>");
    expect(row(0.4, 0)).toContain(">F16 · 0.4 GB total</small>");
  });

  it("renders download-only rows without a reveal button or a download:// path", () => {
    const repo = "org/hub-only-model";
    const markup = render({
      activeDownloads: { [repo]: { repo, state: "downloading", progress: 0.03, downloadedGb: 2.0, totalGb: 67, error: null } },
    });
    const row = rowMarkup(markup, `library:download://${repo}`);
    expect(row).toContain("Downloading 3%");
    expect(row).toContain('aria-label="Pause download: ');
    expect(row).toContain('aria-label="Cancel download"');
    expect(row).not.toContain(`>download://${repo}`);
    expect(row).not.toContain("Show in Finder");
  });

  it("maps a local GGUF folder to its download repo for progress", () => {
    const variant = bf16Variant({
      id: "unsloth/Qwen3.6-35B-A3B-GGUF",
      repo: "unsloth/Qwen3.6-35B-A3B-GGUF",
      name: "Qwen3.6-35B-A3B-GGUF",
      format: "GGUF",
      backend: "llama.cpp",
      quantization: "Q4_K_S",
    });
    const item = makeLibraryItem({
      name: "Qwen3.6-35B-A3B-GGUF",
      path: "/Users/me/AI_Models/unsloth/Qwen3.6-35B-A3B-GGUF",
      format: "GGUF",
      sourceKind: "Directory",
      quantization: "Q4_K_S",
      backend: "llama.cpp",
      sizeGb: 21.7,
      broken: true,
      brokenReason: "GGUF download is incomplete: main model weights are still downloading.",
    });
    const row = renderLocal(item, variant, {
      "unsloth/Qwen3.6-35B-A3B-GGUF": { repo: "unsloth/Qwen3.6-35B-A3B-GGUF", state: "downloading", progress: 0.01, downloadedGb: 2.55, totalGb: 494.14, error: null },
    });
    expect(row).toContain("Downloading 1%");
    expect(row).toContain("2.5 / 494.1 GB downloaded.");
    expect(row).toContain('aria-label="Pause download: ');
    expect(row).toContain('aria-label="Cancel download"');
    expect(row).not.toContain("Chat in a new thread");
  });

  it("offers only Delete model and Reveal on a broken local model with no known repo", () => {
    const item = makeLibraryItem({
      name: "broken-thing",
      path: "/m/broken-thing",
      sourceKind: "Directory",
      format: "PyTorch",
      backend: null,
      quantization: null,
      broken: true,
      brokenReason: "Missing config.json",
    });
    const row = rowMarkup(render({ library: [item] }), `library:${item.path}`);
    expect(row).toContain("BROKEN");
    expect(row).toContain("Missing config.json");
    expect(row).toContain('aria-label="Delete model"');
    expect(row).toContain('aria-label="Show in Finder"');
    expect(row).not.toContain('aria-label="Retry download: ');
    expect(row).not.toContain('aria-label="Delete download"');
  });

  it("shows source kind, directory label and disk totals for local models", () => {
    const item = makeLibraryItem({ name: "custom", path: "/m/custom", sourceKind: "Directory", format: "PyTorch", backend: null, quantization: null, directoryLabel: "External SSD", sizeGb: 10 });
    const markup = render({ library: [item], enabledDirectoryCount: 3 });
    const row = rowMarkup(markup, `library:${item.path}`);
    // The source kind is a tag: it shows in the expanded row (D0179).
    expect(row).not.toContain(">Directory</span>");
    expect(row).toContain("External SSD");
    expect(markup).toContain("10.0 GB on disk · 3 directories");
  });
});

describe("ChatModelsPage: launch actions (lead's decision)", () => {
  it("puts Chat in a new thread first and Use in this chat / Load for server in the menu of an installed row", () => {
    const item = makeLibraryItem();
    const variant = makeChatVariant();
    const row = rowMarkup(render({ families: [makeChatFamily({}, [variant])], library: [item] }), `catalog:${variant.id}`);
    expect(row).toContain('aria-label="Chat in a new thread"');
    expect(row).toContain(">Use in this chat</button>");
    expect(row).toContain(">Load for server</button>");
    expect(row).toContain('aria-label="Delete model"');
    expect(row).toContain('aria-label="Show in Finder"');
  });

  it("opens the launch modal with this row's model for each action", () => {
    const item = makeLibraryItem();
    const entries = buildChatEntries([makeChatFamily()], [item], {});
    const onOpen = vi.fn();
    const { launch, overflow } = chatLaunchActions(entries[0], onOpen, t);
    launch.onClick();
    overflow.forEach((action) => action.onClick());
    expect(onOpen.mock.calls).toEqual([
      ["thread", `library:${item.path}`],
      ["chat", `library:${item.path}`],
      ["server", `library:${item.path}`],
    ]);
    // A catalog row with no files keys by catalog id (the modal maps it to local files when it finds them).
    const catalogOnly = buildChatEntries([makeChatFamily({}, [makeChatVariant()])], [], {});
    chatLaunchActions(catalogOnly[0], onOpen, t).launch.onClick();
    expect(onOpen).toHaveBeenLastCalledWith("thread", "catalog:mlx-community/Qwen3-4B-4bit");
  });

  it("disables launching a model the host cannot run, but keeps it listed with a chip", () => {
    const item = makeLibraryItem();
    const markup = render({ families: [makeChatFamily()], library: [item], hostSystem: WINDOWS_CUDA });
    const row = rowMarkup(markup, "catalog:mlx-community/Qwen3-4B-4bit");
    expect(row).toContain("Cannot run on this machine");
    expect(row).toMatch(/<button[^>]*disabled=""[^>]*aria-label="Chat in a new thread"|aria-label="Chat in a new thread"[^>]*disabled=""/);
    expect(row).toContain('aria-label="Delete model"');
  });

  it("offers Convert on an installed catalog model that needs converting (R4)", () => {
    const variant = coderVariant();
    const item = makeLibraryItem({
      name: "Qwen/Qwen3-Coder-Next-FP8",
      path: "/cache/hub/models--Qwen--Qwen3-Coder-Next-FP8",
      format: "Transformers",
      quantization: "FP8",
      sizeGb: 74.9,
    });
    const onConvert = vi.fn();
    const row = rowMarkup(render({ families: [coderFamily(variant)], library: [item], onPrepareCatalogConversion: onConvert }), `catalog:${variant.id}`);
    expect(row).toContain('aria-label="Convert model"');
    expect(rowMarkup(render({ families: [coderFamily(variant)] }), `catalog:${variant.id}`)).not.toContain("Convert model");
  });
});

describe("ChatModelsPage: platform gating (R19)", () => {
  it("hides catalog models the host cannot run when nothing of them is on disk", () => {
    const mlx = makeChatVariant();
    const gguf = makeChatVariant({ id: "org/m-GGUF", repo: "org/m-GGUF", name: "M GGUF", format: "GGUF", backend: "llama.cpp" });
    const markup = render({ families: [makeChatFamily({}, [mlx, gguf])], hostSystem: WINDOWS_CUDA });
    expect(markup).not.toContain(`data-model-id="catalog:${mlx.id}"`);
    expect(markup).toContain('data-model-id="catalog:org/m-GGUF"');
  });
});

describe("ChatModelsPage: favourites", () => {
  it("shows a star on rows with local files and lifts favourites to the top", () => {
    const first = makeLibraryItem({ name: "aaa-model", path: "/m/aaa-model", sourceKind: "Directory", format: "PyTorch", backend: null, quantization: null });
    const second = makeLibraryItem({ name: "zzz-model", path: "/m/zzz-model", sourceKind: "Directory", format: "PyTorch", backend: null, quantization: null });
    const markup = render({
      library: [first, second],
      sort: "name",
      sortDir: "asc",
      favoriteModelRefs: ["/m/zzz-model"],
      onToggleFavoriteModel: vi.fn(),
    });
    expect(markup.indexOf('data-model-id="library:/m/zzz-model"')).toBeLessThan(markup.indexOf('data-model-id="library:/m/aaa-model"'));
    expect(rowMarkup(markup, "library:/m/zzz-model")).toContain('aria-label="Remove from favourites"');
    expect(rowMarkup(markup, "library:/m/aaa-model")).toContain('aria-label="Mark as favourite"');
  });

  it("offers no star on a catalog model that is not on disk", () => {
    const variant = makeChatVariant();
    const row = rowMarkup(render({ families: [makeChatFamily({}, [variant])], onToggleFavoriteModel: vi.fn() }), `catalog:${variant.id}`);
    expect(row).not.toContain("favourite");
  });
});

describe("ChatModelsPage: search, filters and presets", () => {
  const custom = makeLibraryItem({ name: "custom-local", path: "/m/custom-local", sourceKind: "Directory", format: "PyTorch", backend: null, quantization: null, directoryLabel: "External SSD" });
  const variant = makeChatVariant();
  const families = [makeChatFamily({}, [variant])];

  it("filters catalog and local rows with one search box", () => {
    const markup = render({ families, library: [custom], searchInput: "external ssd" });
    expect(markup).toContain('data-model-id="library:/m/custom-local"');
    expect(markup).not.toContain(`data-model-id="catalog:${variant.id}"`);
    const byCatalog = render({ families, library: [custom], searchInput: "qwen3 4b" });
    expect(byCatalog).toContain(`data-model-id="catalog:${variant.id}"`);
    expect(byCatalog).not.toContain('data-model-id="library:/m/custom-local"');
  });

  it("opens on installed or available rows from the presets", () => {
    const installed = render({ families, library: [custom], availability: "installed" });
    expect(installed).toContain('data-model-id="library:/m/custom-local"');
    expect(installed).not.toContain(`data-model-id="catalog:${variant.id}"`);
    const available = render({ families, library: [custom], availability: "available" });
    expect(available).toContain(`data-model-id="catalog:${variant.id}"`);
    expect(available).not.toContain('data-model-id="library:/m/custom-local"');
  });

  it("filters by capability, format and backend on each row's own data", () => {
    const gguf = makeChatVariant({ id: "org/coder-GGUF", repo: "org/coder-GGUF", name: "Coder GGUF", format: "GGUF", backend: "llama.cpp", capabilities: ["coding"] });
    const all = [makeChatFamily({}, [variant, gguf])];
    const coding = render({ families: all, library: [custom], capFilter: "coding" });
    expect(coding).toContain('data-model-id="catalog:org/coder-GGUF"');
    expect(coding).not.toContain(`data-model-id="catalog:${variant.id}"`);
    // An unmatched local model has no capabilities, as on the old My Models tab.
    expect(coding).not.toContain('data-model-id="library:/m/custom-local"');
    const ggufOnly = render({ families: all, library: [custom], formatFilter: "GGUF" });
    expect(ggufOnly).toContain('data-model-id="catalog:org/coder-GGUF"');
    expect(ggufOnly).not.toContain(`data-model-id="catalog:${variant.id}"`);
    const llama = render({ families: all, library: [custom], backendFilter: "llama.cpp" });
    expect(llama).toContain('data-model-id="catalog:org/coder-GGUF"');
    expect(llama).not.toContain('data-model-id="library:/m/custom-local"');
  });

  it("hides the Apple-only acceleration chips on other machines", () => {
    const mac = render({ families });
    expect(mac).toContain(">MTPLX");
    expect(mac).toContain(">TensorFold");
    const pc = render({
      families,
      hostSystem: WINDOWS_CUDA,
      accelCompat: { dflashModels: [], mtplxModels: [], tensorfoldModels: [], turboInstalled: false, turboquantMlxAvailable: false, appleSilicon: false },
    });
    expect(pc).not.toContain(">MTPLX");
    expect(pc).toContain("TurboQuant · memory saver");
  });

});

describe("chat sorts", () => {
  function rows(entries: ChatModelEntry[]): ModelRow<ChatModelEntry>[] {
    return entries.map((entry) => ({ entry, status: resolveModelStatus(entry, { download: entry.source.download }) }));
  }
  const older = makeLibraryItem({ name: "older", path: "/m/older", sourceKind: "Directory", format: "PyTorch", backend: null, quantization: null, lastModified: "2026-01-01 10:00", sizeGb: 5 });
  const newer = makeLibraryItem({ name: "newer", path: "/m/newer", sourceKind: "Directory", format: "PyTorch", backend: null, quantization: null, lastModified: "2026-06-01 10:00", sizeGb: 2 });
  const shortCtx = makeChatVariant({ id: "short", repo: "org/short", name: "Short", contextWindow: "8K", estimatedCompressedMemoryGb: 1 });
  const longCtx = makeChatVariant({ id: "long", repo: "org/long", name: "Long", contextWindow: "128K", estimatedCompressedMemoryGb: 9 });
  const entries = buildChatEntries([makeChatFamily({}, [shortCtx, longCtx])], [older, newer], {});
  const options = chatSortOptions(t);
  const sortBy = (id: string, dir: "asc" | "desc") =>
    sortModelRows(rows(entries), options.find((option) => option.id === id), dir).map((row) => row.entry.name);

  it("sorts by recently modified with catalog-only rows last", () => {
    expect(sortBy("modified", "desc").slice(0, 2)).toEqual(["newer", "older"]);
    expect(sortBy("modified", "asc").slice(0, 2)).toEqual(["older", "newer"]);
    expect(sortBy("modified", "asc").slice(2).sort()).toEqual(["Long", "Short"]);
  });

  it("sorts by context and compressed RAM", () => {
    expect(sortBy("context", "desc")[0]).toBe("Long");
    expect(sortBy("compressed", "desc")[0]).toBe("Long");
    expect(sortBy("compressed", "asc")[0]).toBe("Short");
  });
});
