import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import type { GpuBundleJobState } from "../../../api";
import { isGpuBundleActive } from "../installActions";

const job = (phase: string, done = false) => ({ phase, done }) as unknown as GpuBundleJobState;

describe("GPU runtime status polling in the Video Studio", () => {
  it("counts only a running install as active", () => {
    expect(isGpuBundleActive(null)).toBe(false);
    expect(isGpuBundleActive(job("idle"))).toBe(false);
    expect(isGpuBundleActive(job("done", true))).toBe(false);
    expect(isGpuBundleActive(job("error", true))).toBe(false);
    for (const phase of ["preflight", "downloading", "verifying"]) {
      expect(isGpuBundleActive(job(phase))).toBe(true);
    }
  });

  it("polls only while an install runs, not whenever the video runtime is missing", () => {
    const source = readFileSync(resolve(__dirname, "../../../hooks/useVideoState.ts"), "utf-8");
    expect(source).toContain("isGpuBundleActive(gpuBundleJob) || externalGpuBundleActive");
    expect(source).toContain("if (!backendOnline || !gpuBundleInstallRunning) return;");
    expect(source).not.toContain("if (!backendOnline || videoRuntimeStatus.realGenerationAvailable) return;");
  });
});
