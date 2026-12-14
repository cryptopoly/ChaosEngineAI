import { afterEach, describe, expect, it, vi } from "vitest";

import { installPipPackage } from "./api";

const job = (over: Record<string, unknown>) => ({
  id: "vllm-1", phase: "installing", message: "Starting", error: null, attempts: [], done: false, ...over,
});

describe("installPipPackage with a background job (vLLM on Linux)", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  const run = async (last: Record<string, unknown>) => {
    vi.useFakeTimers();
    let polls = 0;
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      const path = String(url);
      if (path.endsWith("/api/setup/install-vllm/status")) {
        polls += 1;
        if (polls === 1) throw new TypeError("connection reset");
        return new Response(JSON.stringify(polls < 3 ? job({}) : job({ done: true, ...last })));
      }
      if (path.endsWith("/api/setup/install-package")) {
        return new Response(JSON.stringify({ ok: true, output: "Starting", capabilities: {}, job: job({}) }));
      }
      return new Response(JSON.stringify({ capabilities: { vllmAvailable: true } }));
    }));
    const pending = installPipPackage("vllm");
    await vi.advanceTimersByTimeAsync(20000);
    return await pending;
  };

  it("waits for the end through a missed poll", async () => {
    const result = await run({
      phase: "done", message: "vLLM 0.35.0 is ready", attempts: [{ phase: "verify", package: "Verify", ok: true, output: "ok" }],
    });
    expect(result.ok).toBe(true);
    expect(result.output).toContain("vLLM 0.35.0 is ready");
  });

  it("reports a failed job with its reason first", async () => {
    const result = await run({ phase: "error", error: "Only 3 GB free", message: "Only 3 GB free" });
    expect(result.ok).toBe(false);
    expect(result.output.startsWith("Only 3 GB free")).toBe(true);
  });
});
