import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { ModelFit } from "../../types/models";
import { EmptyPickNote } from "../studio/EmptyPickNote";
import { SDCPP_MISSING } from "../models/__tests__/fixtures";

const fit = (status: ModelFit["status"], needGb: number) => ({ status, needGb, usableGb: 7, headroomPct: null, reason: "", basis: "measured" }) as ModelFit;
const sdxl = { id: "sdxl", name: "SDXL", fit: fit("wont-fit", 9) };

describe("why a Studio recommends no model", () => {
  it("names the model that needs the least memory, with the way to the models", () => {
    const html = renderToStaticMarkup(<EmptyPickNote kind="image" rows={[sdxl]} jobs={["pictures"]} onOpenModels={vi.fn()} />);
    expect(html).toContain("No picture model here fits this computer well. SDXL needs the least memory, about 9 GB: it may run at a small size, or not at all.");
    expect(html).toContain(">Open Image Models<");
  });

  it("names the engine that keeps a fitting model away", () => {
    const turbo = { id: "turbo", name: "Turbo", fit: fit("fits", 5.5), engineMissing: { ...SDCPP_MISSING, noBuild: true } };
    const html = renderToStaticMarkup(<EmptyPickNote kind="video" rows={[sdxl, turbo]} jobs={["clip-from-words"]} />);
    expect(html).toContain("No clip model here fits this computer well. Turbo would fit. This model runs on stable-diffusion.cpp, which has no build for this computer.");
    expect(html).not.toContain("<button");
  });

  it("is silent when one fits", () => {
    expect(renderToStaticMarkup(<EmptyPickNote kind="image" rows={[{ ...sdxl, fit: fit("fits", 9) }]} jobs={["pictures"]} />)).toBe("");
  });
});
