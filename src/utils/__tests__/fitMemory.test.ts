// M3, M25: the Studios' memory check and the Models pages' memory column are one figure, the backend's ``fit``.
import { describe, expect, it } from "vitest";
import { memoryAgreeingWithFit, type Fit } from "../../components/models/fit";
import { assessImageGenerationSafety } from "../images";
import { assessVideoGenerationSafety } from "../videos";

const fit = (status: Fit["status"], needGb: number, usableGb: number): Fit => ({
  status, needGb, usableGb, headroomPct: null, reason: "", basis: "estimated",
});

describe("a model's own defaults", () => {
  it("SDXL on a 64 GB Mac: the figure Image Models shows, not the sum of every weights file in the repo", () => {
    const row = { fit: fit("fits", 17, 51.8), recommendedResolution: "1024x1024" };
    const result = assessImageGenerationSafety({
      width: 1024, height: 1024, device: "mps", deviceMemoryGb: 64, baseModelFootprintGb: 53, ...row,
    });
    expect(result.riskLevel).toBe("safe");
    expect(result.estimatedPeakGb).toBe(17);
    expect(memoryAgreeingWithFit({ label: "~53 GB @ 1024×1024" }, row.fit)?.label).toBe("~17 GB @ 1024×1024");
  });

  it("Wan 2.1 1.3B at 832x480 for 4 s on a 64 GB Mac: 23 GB, as on Video Models, not 46", () => {
    const result = assessVideoGenerationSafety({
      width: 832, height: 480, numFrames: 97, device: "mps", deviceMemoryGb: 64, runtimeFootprintMpsGb: 23,
      fit: fit("fits", 23, 51.8), recommendedResolution: "832x480", recommendedFrames: 97,
    });
    expect(result.riskLevel).toBe("safe");
    expect(result.estimatedPeakGb).toBe(23);
  });

  it("never read as danger where the model fits, on any kind of computer or engine", () => {
    for (const usableGb of [8, 10.7, 16, 24, 36, 51.8, 96]) {
      for (const share of [0.1, 0.5, 0.7, 0.71, 0.92, 1]) {
        const verdict = fit(share <= 0.7 ? "fits" : "tight", share * usableGb, usableGb);
        for (const device of ["mps", "cuda", "cpu"]) {
          for (const engine of [null, "mflux", "sdcpp"]) {
            const image = assessImageGenerationSafety({
              width: 1536, height: 1024, device, deviceMemoryGb: usableGb, engine, fit: verdict, recommendedResolution: "1536x1024",
            });
            expect(image.riskLevel).not.toBe("danger");
          }
          for (const skipAttentionEstimate of [true, false]) {
            const video = assessVideoGenerationSafety({
              width: 1280, height: 704, numFrames: 121, device, deviceMemoryGb: usableGb, skipAttentionEstimate,
              fit: verdict, recommendedResolution: "1280x704", recommendedFrames: 121,
            });
            expect(video.riskLevel).not.toBe("danger");
          }
        }
      }
    }
  });
});

describe("a model that only just fits (FS-13)", () => {
  it("is still held back, and the sentence follows from its figures", () => {
    const run = { width: 1024, height: 1024, device: "vulkan", deviceMemoryGb: 16, recommendedResolution: "1024x1024" };
    const near = assessImageGenerationSafety({ ...run, fit: fit("wont-fit", 8.9, 9.6) });
    expect(near).toMatchObject({ riskLevel: "danger", onlyJust: true });
    expect(near.reason).toContain("This run needs about 8.9 GB of the 9.6 GB a model can use here, so there is little to spare. Close large apps first.");
    const over = assessImageGenerationSafety({ ...run, fit: fit("wont-fit", 12, 9.6) });
    expect(over).toMatchObject({ riskLevel: "danger", onlyJust: false });
    expect(over.reason).toContain("The run may fail or be very slow");
  });
});

describe("a larger run", () => {
  it("still warns, with the size the figure is for as the way back", () => {
    const image = assessImageGenerationSafety({
      width: 2048, height: 2048, device: "mps", deviceMemoryGb: 64, fit: fit("fits", 30.8, 51.8), recommendedResolution: "1024x1024",
    });
    expect(image.riskLevel).toBe("danger");
    expect(image.suggestion).toMatchObject({ width: 1024, height: 1024 });
    const clip = assessVideoGenerationSafety({
      width: 832, height: 480, numFrames: 241, device: "mps", deviceMemoryGb: 64,
      fit: fit("fits", 23, 51.8), recommendedResolution: "832x480", recommendedFrames: 97,
    });
    expect(clip.riskLevel).toBe("danger");
    expect(clip.suggestion).toMatchObject({ width: 832, height: 480, numFrames: 97 });
  });
});

describe("a larger clip on a graphics card that moves the model's parts on and off it", () => {
  const at = (row: { needGb: number; usableGb: number; recommended: [string, number] }, width: number, height: number, numFrames: number, skipAttentionEstimate = false) =>
    assessVideoGenerationSafety({
      width, height, numFrames, device: "cuda:0", deviceMemoryGb: row.usableGb, skipAttentionEstimate,
      fit: { ...fit("tight", row.needGb, row.usableGb), inParts: true },
      recommendedResolution: row.recommended[0], recommendedFrames: row.recommended[1],
    });

  it("adds nothing until its own work passes the model's peak: 720p stays on offer for LTX-2.3 on 24 GB", () => {
    const ltx = { needGb: 22.5, usableGb: 24, recommended: ["768x512", 97] as [string, number] };
    expect(at(ltx, 1280, 704, 97)).toMatchObject({ riskLevel: "caution", estimatedPeakGb: 22.5 });
    expect(at(ltx, 1280, 704, 249).riskLevel).toBe("danger");
    // The distilled rows have a fixed sampler on every engine; only the Mac engine's clips grow by its own figures.
    expect(at(ltx, 1280, 704, 97, true)).toMatchObject({ riskLevel: "caution", estimatedPeakGb: 22.5 });
  });

  it("then grows with the clip, as measured for Wan 2.2 5B", () => {
    const wan = { needGb: 18, usableGb: 24, recommended: ["1280x704", 121] as [string, number] };
    expect(at(wan, 1280, 704, 193).estimatedPeakGb).toBeCloseTo(21.9, 0);
    expect(at(wan, 1280, 704, 257).riskLevel).toBe("danger");
  });

  it("grows from the first frame when the whole model stays on the card", () => {
    const whole = assessVideoGenerationSafety({
      width: 1280, height: 704, numFrames: 97, device: "cuda:0", deviceMemoryGb: 24,
      fit: fit("tight", 16.7, 24), recommendedResolution: "832x480", recommendedFrames: 97,
    });
    expect(whole.estimatedPeakGb).toBeCloseTo(16.7 + 3.4, 0);
  });
});

describe("a model that the card would hold and the system memory beside it does not", () => {
  // LTX-2.5 in 4-bit on a 24 GB card with 48 or 32 GB of RAM: its run was refused though the page said it fits.
  const run = (over: object) => ({
    width: 768, height: 512, numFrames: 97, device: "cuda:0", deviceMemoryGb: 24,
    recommendedResolution: "768x512", recommendedFrames: 97, fit: { ...fit("wont-fit", 38, 36), systemMemory: true, inParts: true, ...over },
  });

  it("says that it is the system memory, at every size, with no smaller one to try", () => {
    for (const size of [{}, { width: 512, height: 320, numFrames: 25 }]) {
      const said = assessVideoGenerationSafety({ ...run({}), ...size, otherResidentGb: 10 });
      expect(said).toMatchObject({ riskLevel: "danger", estimatedPeakGb: 38, suggestion: null, cannotRun: false });
      expect(said.reason).toContain("about 38 GB of system RAM on its way to the graphics card, and a model can use about 36 GB of it here");
    }
    const picture = assessImageGenerationSafety({ ...run({}), width: 2048, height: 2048, recommendedResolution: "1024x1024" });
    expect(picture).toMatchObject({ riskLevel: "danger", estimatedPeakGb: 38, suggestion: null });
  });

  it("offers no way to run it when it is more than there is", () => {
    const said = assessVideoGenerationSafety(run({ usableGb: 24, overTotal: true }));
    expect(said).toMatchObject({ riskLevel: "danger", cannotRun: true });
    expect(said.reason).toContain("more than this computer has, so it cannot run here");
  });
});

describe("a model that does not fit", () => {
  it("says so on a Mac at any size, with no smaller size to try", () => {
    const at = (size: number) => assessImageGenerationSafety({
      width: size, height: size, device: "mps", deviceMemoryGb: 16, fit: fit("wont-fit", 21.2, 10.7), recommendedResolution: "1024x1024",
    });
    for (const size of [512, 1024]) {
      expect(at(size).riskLevel).toBe("danger");
      expect(at(size).suggestion).toBeNull();
    }
  });

  it("offers a smaller clip on a graphics card, where a smaller clip frees memory", () => {
    // Wan 2.2 5B on a 16 GB card: 17.6 GB at 1280x704 for 5 s; about 11 GB was measured at 832x480 for 2 s.
    const wan = {
      device: "cuda:0", deviceMemoryGb: 16, fit: fit("wont-fit", 17.6, 16), recommendedResolution: "1280x704", recommendedFrames: 121,
    };
    const full = assessVideoGenerationSafety({ ...wan, width: 1280, height: 704, numFrames: 121 });
    expect(full.riskLevel).toBe("danger");
    expect(full.suggestion).not.toBeNull();
    const small = assessVideoGenerationSafety({ ...wan, width: 832, height: 480, numFrames: 49 });
    expect(small.riskLevel).toBe("safe");
    expect(small.estimatedPeakGb).toBeCloseTo(11.3, 0);
  });
});

it("counts what a loaded chat model holds, and names it", () => {
  const run = {
    width: 1024, height: 1024, device: "mps", deviceMemoryGb: 64, fit: fit("fits", 26.4, 51.8), recommendedResolution: "1024x1024",
  };
  expect(assessImageGenerationSafety(run).riskLevel).toBe("safe");
  const beside = assessImageGenerationSafety({ ...run, otherResidentGb: 33 });
  expect(beside.riskLevel).toBe("danger");
  expect(beside.reason).toMatch(/chat model holds about 33 GB/);
});
