import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { LlamaCudaJobState, LlamaCudaStatus } from "../../api";
import type { UseLlamaCudaInstallReturn } from "../../hooks/useLlamaCudaInstall";

const hook: { value: UseLlamaCudaInstallReturn } = {
  value: { status: null, job: null, error: null, running: false, install: vi.fn() },
};
vi.mock("../../hooks/useLlamaCudaInstall", () => ({ useLlamaCudaInstall: () => hook.value }));

import { LlamaCudaNotice } from "../LlamaCudaNotice";

function status(overrides: Partial<LlamaCudaStatus> = {}): LlamaCudaStatus {
  return {
    supported: true, canInstall: true, state: "not-installed", message: "", os: "windows", arch: "x64",
    driverMajor: 621, driverCuda: "13.5", driverTooOld: false, verified: false, cudaVersion: "13.5", tag: "b12969",
    installed: false, installedCuda: null, path: null, inUse: false, disabled: false, ...overrides,
  };
}

function job(overrides: Partial<LlamaCudaJobState> = {}): LlamaCudaJobState {
  return {
    id: "llama-cuda-install", phase: "downloading", message: "Downloading", packageCurrent: null, percent: 42,
    error: null, startedAt: 1, finishedAt: 0, log: [], done: false, ...overrides,
  };
}

function render(next: Partial<UseLlamaCudaInstallReturn>): string {
  hook.value = { status: null, job: null, error: null, running: false, install: vi.fn(), ...next };
  return renderToStaticMarkup(<LlamaCudaNotice />);
}

describe("LlamaCudaNotice (D0212)", () => {
  const stored = new Map<string, string>();
  beforeEach(() => {
    stored.clear();
    vi.stubGlobal("window", {
      localStorage: { getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => stored.set(key, value) },
    });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("offers the CUDA build on an NVIDIA PC that does not have it", () => {
    const html = render({ status: status() });
    expect(html).toContain("Chat models run on the Vulkan build");
    expect(html).toContain("Install CUDA build");
    expect(html).toContain("Hide");
  });

  it("calls it an update when an older CUDA build is there from before an app update", () => {
    const html = render({ status: status({ outdatedTag: "b13099", tag: "b13171" }) });
    expect(html).toContain("Update CUDA build");
    expect(html).toContain("Your CUDA build (b13099) is older than this version of the app needs (b13171)");
    expect(html).not.toContain("Install CUDA build");
  });

  it("says nothing when the CUDA build is in use, cannot install, is switched off or there is no NVIDIA driver", () => {
    expect(render({ status: status({ state: "in-use", installed: true, inUse: true }) })).toBe("");
    expect(render({ status: status({ state: "driver-too-old", canInstall: false, driverTooOld: true }) })).toBe("");
    expect(render({ status: status({ disabled: true }) })).toBe("");
    expect(render({ status: status({ supported: false, canInstall: false, state: "no-driver" }) })).toBe("");
    expect(render({ status: null })).toBe("");
  });

  it("shows the install's progress without the buttons, then that the next load uses it", () => {
    const running = render({ status: status(), job: job(), running: true });
    expect(running).toContain("Downloading 42%");
    expect(running).not.toContain("Install CUDA build");
    const done = render({
      status: status({ state: "in-use", installed: true, inUse: true }),
      job: job({ phase: "done", done: true, percent: 100 }),
    });
    expect(done).toContain("The model you load next runs on it.");
  });

  it("shows an install error", () => {
    expect(render({ status: status(), job: job({ phase: "error", done: true, error: "download failed" }) })).toContain(
      "download failed",
    );
  });

  it("stays hidden once hidden", () => {
    stored.set("chaosengine.llamaCudaNoticeHidden", "1");
    expect(render({ status: status() })).toBe("");
  });
});
