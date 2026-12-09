import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { runSystemInstall, type SystemInstallJob } from "./setup";

function job(over: Partial<SystemInstallJob>): SystemInstallJob {
  return {
    package: "llama-server-turbo", status: "running", ok: false, done: false, step: null, output: "", lineCount: 0,
    startedAt: 1, finishedAt: null, elapsedSeconds: 0, returncode: null, ...over,
  };
}

afterEach(() => vi.unstubAllGlobals());

describe("runSystemInstall", () => {
  it("starts the job, hands every poll to the terminal and returns the finished job", async () => {
    const polls = [
      job({ step: "Cloning", output: "==> Cloning", elapsedSeconds: 1 }),
      job({ step: "Building", output: "==> Cloning\n==> Building", elapsedSeconds: 2 }),
      job({ status: "success", ok: true, done: true, output: "==> Cloning\n==> Building\nDone", elapsedSeconds: 3 }),
    ];
    const seen: string[] = [];
    const fetchMock = vi.fn(async (url: string, init: RequestInit = {}) => {
      if (url.endsWith("/api/auth/session")) return { ok: true, status: 200, json: async () => ({ apiToken: "t" }) } as Response;
      if (url.endsWith("/api/setup/system-install/start")) {
        expect(JSON.parse(String(init.body))).toEqual({ package: "llama-server-turbo" });
        return { ok: true, status: 200, json: async () => job({}) } as Response;
      }
      expect(url).toContain("/api/setup/system-install/status?package=llama-server-turbo");
      const next = polls.shift()!;
      return { ok: true, status: 200, json: async () => next } as Response;
    });
    vi.stubGlobal("fetch", fetchMock);
    const result = await runSystemInstall("llama-server-turbo", (j) => seen.push(j.step ?? "-"), { sleep: async () => undefined });
    expect(seen).toEqual(["-", "Cloning", "Building", "-"]);
    expect(result.ok).toBe(true);
    expect(result.output).toContain("Done");
  });
});
