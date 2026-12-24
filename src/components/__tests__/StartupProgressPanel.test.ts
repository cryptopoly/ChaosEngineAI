import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeEach, describe, expect, it, vi } from "vitest";

const tauri = vi.hoisted(() => ({ isTauri: vi.fn(() => true), invoke: vi.fn() }));
vi.mock("@tauri-apps/api/core", () => tauri);

import type { TauriBackendInfo } from "../../types";
import { StartupProgressPanel, startupFailure, startupNote } from "../StartupProgressPanel";

function makeInfo(overrides: Partial<TauriBackendInfo> = {}): TauriBackendInfo {
  return {
    apiBase: "http://127.0.0.1:8876",
    port: 8876,
    managedByTauri: true,
    processRunning: true,
    started: false,
    startupError: null,
    ...overrides,
  };
}

describe("startupFailure / startupNote", () => {
  it("reports nothing before the shell has anything to say", () => {
    expect(startupFailure(null)).toBeNull();
    expect(startupNote(null)).toBeNull();
    expect(startupFailure(makeInfo())).toBeNull();
    expect(startupNote(makeInfo())).toBeNull();
  });

  it("calls a message on a dead sidecar a failure", () => {
    const info = makeInfo({
      processRunning: false,
      startupError: "The backend sidecar exited with status signal: 9 (SIGKILL).",
    });
    expect(startupFailure(info)).toBe("The backend sidecar exited with status signal: 9 (SIGKILL).");
    expect(startupNote(info)).toBeNull();
  });

  it("keeps waiting while the sidecar still runs", () => {
    const info = makeInfo({
      processRunning: true,
      startupError: "The backend sidecar has not answered yet and may still be starting.",
    });
    expect(startupFailure(info)).toBeNull();
    expect(startupNote(info)).toBe("The backend sidecar has not answered yet and may still be starting.");
  });

  it("treats a missing processRunning flag as a stopped sidecar", () => {
    const info = makeInfo({ processRunning: undefined, startupError: "Failed to start the backend sidecar: denied" });
    expect(startupFailure(info)).toBe("Failed to start the backend sidecar: denied");
  });
});

describe("the waiting screen", () => {
  const screen = (props: Partial<Parameters<typeof StartupProgressPanel>[0]>) =>
    renderToStaticMarkup(createElement(StartupProgressPanel, { elapsedSeconds: 2, backendOnline: false, tauriBackend: makeInfo(), ...props }));

  beforeEach(() => tauri.isTauri.mockReturnValue(true));

  it("has one plain title for every phase, with the phase in small print (FS-17)", () => {
    const phases = [
      [{ elapsedSeconds: 2 }, "Starting backend sidecar"],
      [{ elapsedSeconds: 9 }, "Preparing runtime"],
      [{ elapsedSeconds: 20 }, "Starting Python runtime"],
      [{ elapsedSeconds: 40 }, "Waiting for backend"],
      [{ backendOnline: true }, "Loading workspace state"],
    ] as const;
    for (const [props, phase] of phases) {
      const html = screen(props);
      expect(html).toContain('<div class="loading-state-title">Getting ready</div>');
      expect(html).toContain("The first start, and the first one after an update, can take a minute.");
      expect(html).toContain(`<div class="loading-state-elapsed">${phase} · `);
    }
    expect(screen({ elapsedSeconds: 46 })).toContain("close the app and open it again");
  });

  it("waits for a backend in a browser instead of describing a desktop start that is not happening", () => {
    tauri.isTauri.mockReturnValue(false);
    const html = screen({ tauriBackend: null });
    expect(html).toContain("Waiting for the backend");
    expect(html).not.toMatch(/sidecar|runtime|first start/i);
  });

  it("has a way on when the start failed (FS-03)", () => {
    const failed = { processRunning: false, startupError: "No space left on device" };
    const html = screen({ tauriBackend: makeInfo({ ...failed, logPath: "/tmp/backend.log" }) });
    expect(html).toContain("No space left on device");
    expect([...html.matchAll(/<button[^>]*>(?:<span[^>]*>)?([^<]+)/g)].map((match) => match[1])).toEqual(["Try again", "Copy details", "Show log file"]);
    expect(screen({ tauriBackend: makeInfo(failed) })).not.toContain("Show log file"); // there is none yet
  });
});
