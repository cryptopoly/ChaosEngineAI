import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    // Plain {name} placeholders are filled in, as the ICU post-processor does; plural forms are left as they are.
    t: (_k: string, o?: Record<string, unknown> & { defaultValue?: string }) =>
      (o?.defaultValue ?? _k).replace(/\{(\w+)\}/g, (match, name: string) => (o && name in o ? String(o[name]) : match)),
  }),
}));

import { StatusBanners } from "../StatusBanners";

type Props = Parameters<typeof StatusBanners>[0];

function render(extra: Partial<Props>): string {
  const props = {
    gpuStatus: { showBanner: false, status: null, dismiss: () => undefined },
    cudaTorchResult: null,
    installingCudaTorch: false,
    handleInstallCudaTorch: async () => undefined,
    error: null,
    rebuildingLlama: false,
    handleRebuildLlamaCpp: async () => undefined,
    rebuildOutput: null,
    setRebuildOutput: () => undefined,
    ...extra,
  } as unknown as Props;
  return renderToStaticMarkup(<StatusBanners {...props} />);
}

const shell = {
  apiBase: "http://127.0.0.1:8876",
  port: 8876,
  managedByTauri: true,
  processRunning: false,
  started: false,
  launcherMode: "embedded",
  logPath: "C:/Temp/chaosengine-backend-8876.log",
};

describe("StatusBanners", () => {
  it("tells of PyTorch without CUDA in the page's own words, never the backend's English", () => {
    const status = { cpuFallbackWarning: true, recommendation: "pip install torch" };
    const html = render({ gpuStatus: { showBanner: true, status, dismiss: () => undefined } as unknown as Props["gpuStatus"] });
    expect(html).toContain("image and video generation will be very slow");
    expect(html).not.toContain("pip install");
    expect(html).toContain("Install CUDA torch");
  });

  it("asks for a restart of the computer after an NVIDIA driver update, and offers no PyTorch for it (B1698)", () => {
    const status = { cpuFallbackWarning: false, driverRestartNeeded: true };
    const html = render({ gpuStatus: { showBanner: false, status, dismiss: () => undefined } as unknown as Props["gpuStatus"] });
    expect(html).toMatch(/role="status">The NVIDIA driver was updated\. Restart the computer/);
    expect(html).not.toContain("Install CUDA torch");
    expect(render({})).not.toContain("Restart the computer");
  });

  it("says the backend is not answering while it is offline", () => {
    const html = render({ backendOffline: true });
    expect(html).toContain("backend-offline-banner");
    expect(html).toContain('role="status"');
    expect(html).toContain("The backend is not answering.");
  });

  it("says that chats cannot be saved for as long as it lasts, beside an error and with nothing to dismiss (CHAT-02)", () => {
    const html = render({ chatsNotSaved: true, error: "Download failed", onDismissError: () => undefined });
    expect(html).toMatch(/<div class="notice-banner warn-banner" role="status">Your chats cannot be saved\.[^<]*<\/div>/);
    expect(html).toContain("Download failed");
    expect(render({ chatsNotSaved: false })).not.toContain("cannot be saved");
  });

  it("promises a reconnect only while the shell is starting the backend again", () => {
    const restarting = render({
      backendOffline: true,
      backendInfo: { ...shell, restartState: "scheduled" },
      onRestartBackend: () => undefined,
    });
    expect(restarting).toContain("being started again");
    expect(restarting).toContain("The app reconnects by itself.");
    expect(restarting).not.toContain("Restart backend");

    for (const backendInfo of [
      { ...shell, restartState: "gaveUp" as const },
      { ...shell, restartState: "idle" as const },
      { ...shell, restartState: "idle" as const, processRunning: true },
      { ...shell, launcherMode: "attached" },
      null,
    ]) {
      const html = render({ backendOffline: true, backendInfo, onRestartBackend: () => undefined });
      expect(html).not.toContain("The app reconnects by itself.");
    }
  });

  it("shows Restart and the reason once the app stopped trying", () => {
    const html = render({
      backendOffline: true,
      backendInfo: { ...shell, restartState: "gaveUp", recentExits: 3, restartReason: "exit code: 1\nMemoryError: boom" },
      onRestartBackend: () => undefined,
    });
    expect(html).toContain("was not started again");
    expect(html).toContain("Restart backend");
    expect(html).toContain("MemoryError: boom");
    expect(html).toContain("chaosengine-backend-8876.log");
    expect(html).toContain("in the last minute");
  });

  it("disables Restart while another action runs", () => {
    const html = render({
      backendOffline: true,
      backendInfo: { ...shell, restartState: "gaveUp" },
      onRestartBackend: () => undefined,
      restartBusy: true,
    });
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Restart backend<\/button>/);
  });

  it("offers Restart for a stopped backend, never for one the app did not start", () => {
    expect(render({ backendOffline: true, backendInfo: { ...shell, restartState: "idle" }, onRestartBackend: () => undefined }))
      .toContain("Restart backend");
    const external = render({
      backendOffline: true,
      backendInfo: { ...shell, launcherMode: "attached", restartState: "gaveUp" },
      onRestartBackend: () => undefined,
    });
    expect(external).not.toContain("Restart backend");
    expect(external).toContain("once it answers again");
  });

  it("shows nothing about the backend while it is online", () => {
    expect(render({})).not.toContain("backend-offline-banner");
    expect(render({ backendOffline: false })).not.toContain("backend-offline-banner");
  });

  it("keeps the error banner beside the offline notice", () => {
    const html = render({ backendOffline: true, error: "Could not save." });
    expect(html).toContain("Could not save.");
    expect(html).toContain("backend-offline-banner");
  });

  const tooOld = "Speculative decoding needs a newer llama-server (the installed one has no --spec-type); update ChaosEngineAI to get one.";

  it("offers the llama.cpp rebuild for an outdated llama-server in a dev build", () => {
    vi.stubEnv("DEV", true);
    try {
      expect(render({ error: tooOld })).toContain("Rebuild llama.cpp");
      expect(render({ error: "Could not save." })).not.toContain("Rebuild llama.cpp");
    } finally {
      vi.unstubAllEnvs();
    }
  });

  it("offers no rebuild in an installed app, which has no source checkout", () => {
    vi.stubEnv("DEV", false);
    try {
      const html = render({ error: tooOld });
      expect(html).toContain("update ChaosEngineAI");
      expect(html).not.toContain("Rebuild llama.cpp");
    } finally {
      vi.unstubAllEnvs();
    }
  });

  it("announces an error as an alert and offers Dismiss when it can be cleared", () => {
    const html = render({ error: "Could not save.", onDismissError: () => undefined });
    expect(html).toContain('role="alert"');
    expect(html).toContain("Dismiss");
    expect(render({ error: "Could not save." })).not.toContain("Dismiss");
  });
});
