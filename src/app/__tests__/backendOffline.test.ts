import { describe, expect, it } from "vitest";
import { backendOfflineKind, canRestartBackend, shellReportsBackendDown } from "../backendOffline";
import type { TauriBackendInfo } from "../../types";

function info(extra: Partial<TauriBackendInfo> = {}): TauriBackendInfo {
  return {
    apiBase: "http://127.0.0.1:8876",
    port: 8876,
    managedByTauri: true,
    processRunning: true,
    started: true,
    launcherMode: "embedded",
    restartState: "idle",
    ...extra,
  };
}

describe("backendOfflineKind", () => {
  it("promises a reconnect only while the shell is starting its sidecar again", () => {
    expect(backendOfflineKind(info({ restartState: "scheduled", processRunning: false }), false)).toBe("restarting");
    expect(backendOfflineKind(info({ restartState: "restarting", processRunning: false }), false)).toBe("restarting");
  });

  it("gives up with a Restart button after too many deaths", () => {
    const kind = backendOfflineKind(info({ restartState: "gaveUp", processRunning: false }), false);
    expect(kind).toBe("gaveUp");
    expect(canRestartBackend(kind)).toBe(true);
  });

  it("tells a stopped sidecar from a running one that does not answer", () => {
    expect(backendOfflineKind(info({ processRunning: false }), false)).toBe("stopped");
    expect(backendOfflineKind(info({ processRunning: true, started: false }), false)).toBe("unresponsive");
  });

  it("never offers to restart a backend the app did not start", () => {
    const cases = [
      backendOfflineKind(info({ launcherMode: "attached", restartState: "gaveUp" }), false),
      backendOfflineKind(info({ restartState: "gaveUp" }), true),
      backendOfflineKind(info({ managedByTauri: false }), false),
      backendOfflineKind(null, false),
    ];
    for (const kind of cases) {
      expect(kind).toBe("external");
      expect(canRestartBackend(kind)).toBe(false);
    }
  });

  it("does not offer Restart while a restart is already coming", () => {
    expect(canRestartBackend("restarting")).toBe(false);
  });

  it("treats a shell without restart fields (an older build) as not restarting", () => {
    expect(backendOfflineKind(info({ restartState: undefined, processRunning: false }), false)).toBe("stopped");
  });
});

describe("shellReportsBackendDown", () => {
  it("is true once the shell's sidecar exited or is being restarted", () => {
    expect(shellReportsBackendDown(info({ processRunning: false }))).toBe(true);
    expect(shellReportsBackendDown(info({ restartState: "restarting", processRunning: true, started: false }))).toBe(true);
    expect(shellReportsBackendDown(info({ restartState: "gaveUp", processRunning: false }))).toBe(true);
  });

  it("leaves a running sidecar to the backend's own answer", () => {
    expect(shellReportsBackendDown(info({ processRunning: true, started: false }))).toBe(false);
    expect(shellReportsBackendDown(info())).toBe(false);
  });

  it("knows nothing about a backend it did not start", () => {
    expect(shellReportsBackendDown(info({ launcherMode: "attached", processRunning: false }))).toBe(false);
    expect(shellReportsBackendDown(info({ managedByTauri: false, processRunning: false }))).toBe(false);
    expect(shellReportsBackendDown(null)).toBe(false);
  });
});
