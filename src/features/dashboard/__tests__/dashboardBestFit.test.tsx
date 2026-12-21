import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { emptyWorkspace as defaultWorkspace } from "../../../defaults";
import type { ChatPick, Recommendation } from "../../../types";
import { DashboardTab } from "../DashboardTab";

// D-105 B and E (FU-456, FU-457): the Dashboard names the catalogue's best-fit row with its own headroom, and a new
// user gets a "Start here" card that points at the Models pages and names no model.

const PICK: ChatPick = {
  variantId: "org/bonsai-GGUF", familyId: "bonsai", name: "Ternary Bonsai 2 27B GGUF", repo: "org/bonsai-GGUF",
  sizeGb: 7.8, paramsB: 27, availableLocally: false,
  fit: { status: "fits", needGb: 10.4, usableGb: 24, headroomPct: 57, reason: "x", basis: "estimated" },
  tokS: 233.4, tokSBasis: "measured", hardwareLabel: "NVIDIA GPU, 24 GB VRAM",
};

const SYSTEM = { ...defaultWorkspace.system, gpuVramTotalGb: 24, gpuUnifiedMemory: false, hardwareSummary: "Windows PC" };

function render(recommendation: Partial<Recommendation>, extra: Partial<Parameters<typeof DashboardTab>[0]> = {}): string {
  return renderToStaticMarkup(
    <DashboardTab
      system={SYSTEM}
      recommendation={{ ...defaultWorkspace.recommendation, title: "Recommended target: 14B GGUF", targetModel: "14B", ...recommendation }}
      runtime={defaultWorkspace.runtime}
      activity={[]}
      backendOnline
      onOpenModels={() => undefined}
      {...extra}
    />,
  );
}

describe("Dashboard best fit", () => {
  it("names the row, its download size, the GPU memory it needs and the measured speed", () => {
    const markup = render({ bestFit: PICK, chatPicks: [PICK], headroomPercent: 57, targetModel: PICK.name });
    expect(markup).toContain("Ternary Bonsai 2 27B GGUF");
    expect(markup).toContain("7.8 GB download · needs about 10 GB of 24 GB GPU memory · 233 tok/s, measured on this computer");
    expect(markup).toContain("Headroom for Ternary Bonsai 2 27B GGUF");
    expect(markup).not.toContain("14B GGUF");
    // The headroom bar appears once, not twice (Live stats no longer repeats it).
    expect(markup.match(/Headroom for/g)).toHaveLength(1);
  });

  it("without a pick keeps the size class and shows no headroom bar", () => {
    const markup = render({ bestFit: null, chatPicks: [], headroomPercent: null });
    expect(markup).toContain("Recommended target: 14B GGUF");
    expect(markup).not.toContain("Headroom for");
  });

  it("opens on Start here when no chat model is on disk, and not otherwise", () => {
    const fresh = render({ bestFit: PICK, headroomPercent: 57 }, { hasChatModel: false });
    expect(fresh).toContain("Start here");
    expect(fresh).toContain("first download a model for it from that area&#x27;s Models page");
    expect(fresh.indexOf("Start here")).toBeLessThan(fresh.indexOf("Live system stats"));
    expect(render({ bestFit: PICK }, { hasChatModel: true })).not.toContain("Start here");
    expect(render({ bestFit: PICK }, { hasChatModel: undefined })).not.toContain("Start here");
    // Without a first-run card the best fit stays in Hardware Fit.
    expect(render({ bestFit: PICK }, { hasChatModel: true })).toContain("Best fit for this computer");
  });

  it("leaves Hardware Fit out on first run; Start here offers only the ranked pick (SHELL-16)", () => {
    const fresh = render({ bestFit: PICK, chatPicks: [PICK], headroomPercent: 57 }, { hasChatModel: false });
    // The size-ordered best fit is not the first-run pick: only the quality-ranked advice is.
    expect(fresh).not.toContain(PICK.name);
    expect(fresh).not.toContain("Hardware fit");
    expect(fresh).not.toContain("Best fit for this computer");
    expect(fresh).not.toContain("Headroom for");
    expect(fresh).not.toContain("Pick a thread model");
    const withPick = render({ bestFit: PICK }, {
      hasChatModel: false,
      firstRunPick: { repo: "ggml-org/Qwen4-35B-A3B-GGUF", pick: { job: "film-lead", pick: "best", id: "q4", name: "Qwen4 35B A3B", reason: "r", thin: false, tight: false, installed: false, gated: false, sizeGb: 32.9 } },
      onGetFirstRunPick: () => undefined,
    });
    expect(withPick).toContain("Get Qwen4 35B A3B");
    expect(withPick).toMatch(/<button class="primary-button"[^>]*>Get Qwen4 35B A3B<\/button>/);
  });

  it("puts the empty process table under a closed disclosure and shows a busy one open", () => {
    const empty = render({ bestFit: PICK });
    expect(empty).toContain("Model processes");
    expect(empty).toMatch(/<details class="disclosure" id="disclosure-dashboard-processes">/);
    const busy = renderToStaticMarkup(
      <DashboardTab
        system={{
          ...SYSTEM,
          runningLlmProcesses: [{ pid: 4242, name: "llama-server", owner: "ChaosEngineAI", memoryGb: 5.1, cpuPercent: 3, kind: "llama_server", modelStatus: "active", modelName: "Mock" }],
        }}
        recommendation={{ ...defaultWorkspace.recommendation, bestFit: PICK }}
        runtime={defaultWorkspace.runtime}
        activity={[]}
        backendOnline
      />,
    );
    expect(busy).toContain("llama-server");
    expect(busy).not.toContain("disclosure-dashboard-processes");
  });
});
