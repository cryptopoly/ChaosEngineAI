import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import type { VllmJobState, VllmStatus } from "../../api";
import type { UseVllmInstallReturn } from "../../hooks/useVllmInstall";

const hook: { value: UseVllmInstallReturn } = {
  value: { status: null, job: null, error: null, running: false, install: vi.fn() },
};
vi.mock("../../hooks/useVllmInstall", () => ({ useVllmInstall: () => hook.value }));

import { VllmPanel } from "./VllmPanel";

const STATUS: VllmStatus = {
  supported: true, reason: null, installed: false, version: null, torchVersion: null, pinnedVersion: "9.9.9",
  updateAvailable: false, venvPath: "/home/me/.chaosengine/vllm-venv", sharedInstall: null,
};

function render(status: Partial<VllmStatus> | null, over: Partial<UseVllmInstallReturn> = {}, online = true): string {
  hook.value = {
    status: status && { ...STATUS, ...status }, job: null, error: null, running: false, install: vi.fn(), ...over,
  };
  return renderToStaticMarkup(<VllmPanel backendOnline={online} />);
}

describe("VllmPanel", () => {
  it("shows nothing where vLLM has no environment of its own, or before the state is known", () => {
    expect(render({ supported: false, reason: "Linux only" })).toBe("");
    expect(render(null)).toBe("");
    expect(render({}, {}, false)).toBe("");
  });

  it("offers the install, its folder and what TriAttention can not do with it", () => {
    const html = render({});
    expect(html).toContain("vLLM 9.9.9 goes into /home/me/.chaosengine/vllm-venv");
    expect(html).toContain("TriAttention does not run with it");
    expect(html).toContain("Install vLLM</button>");
    expect(html).not.toContain("disabled");
  });

  it("blocks the button while a job runs and shows why one was refused", () => {
    const job = {
      id: "vllm-1", phase: "installing", message: "Installing", packageCurrent: "Install vLLM", packageIndex: 3,
      packageTotal: 5, percent: 60, targetDir: null, error: null, startedAt: 1, finishedAt: 0, attempts: [], done: false,
    } as VllmJobState;
    expect(render({}, { job, running: true })).toMatch(/disabled=""[^>]*>Installing\.\.\./);
    expect(render({}, { error: "A model is loaded with vLLM." })).toContain("A model is loaded with vLLM.");
  });

  it("offers the newer pin to an older install", () => {
    const html = render({ installed: true, version: "9.8.0", updateAvailable: true });
    expect(html).toContain("vLLM 9.8.0 is installed in");
    expect(html).toContain("Update to 9.9.9</button>");
  });

  it("tells the owner of an old shared install how to move, before and after", () => {
    const sharedInstall = { version: "0.28.1", path: "/extras" };
    expect(render({ sharedInstall })).toContain("nothing is deleted from the old folder");
    const after = render({ installed: true, version: "9.9.9", sharedInstall });
    expect(after).toContain("no longer uses it and has not removed anything");
    expect(after).toContain("/extras");
  });
});
