import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { ModelFit } from "../../types/models";
import { EmptyPickNote } from "../studio/EmptyPickNote";
import { engineMissingText } from "../studio/engineText";
import { MFLUX_MISSING, SDCPP_MISSING } from "../models/__tests__/fixtures";

const fit = (status: ModelFit["status"], needGb: number) => ({ status, needGb, usableGb: 7, headroomPct: null, reason: "", basis: "measured" }) as ModelFit;
const sdxl = { id: "sdxl", name: "SDXL", fit: fit("wont-fit", 9) };

describe("why a Studio recommends no model", () => {
  it("names the model that needs the least memory, with the way to the models", () => {
    const html = renderToStaticMarkup(<EmptyPickNote kind="image" rows={[sdxl]} jobs={["pictures"]} onOpenModels={vi.fn()} />);
    expect(html).toContain("No picture model here fits this computer well. SDXL asks for the least memory of those you can use here: about 9 GB, and a model can use about 7 GB on this computer.");
    expect(html).toContain(">Open Image Models<");
  });

  it("names the one that can be used, then the smaller one an engine keeps away", () => {
    const turbo = { id: "turbo", name: "Turbo", fit: fit("fits", 5.5), engineMissing: SDCPP_MISSING };
    const html = renderToStaticMarkup(<EmptyPickNote kind="video" rows={[sdxl, turbo]} jobs={["clip-from-words"]} />);
    expect(html).toContain("No clip model here fits this computer well. SDXL asks for the least memory");
    expect(html).toContain(`on this computer. Turbo takes less, about 5.5 GB. ${engineMissingText(SDCPP_MISSING)}`);
    expect(html).not.toContain("<button");
  });

  it("leaves the engine out when the chosen model's own notice beside it gives the same reason", () => {
    const turbo = { id: "turbo", name: "Turbo", fit: fit("fits", 5.5), engineMissing: SDCPP_MISSING };
    const html = renderToStaticMarkup(<EmptyPickNote kind="image" rows={[sdxl, turbo]} jobs={["pictures"]} said={SDCPP_MISSING} />);
    expect(html).toContain("SDXL asks for the least memory");
    expect(html).not.toContain("Turbo");
    const other = renderToStaticMarkup(<EmptyPickNote kind="image" rows={[sdxl, turbo]} jobs={["pictures"]} said={MFLUX_MISSING} />);
    expect(other).toContain(engineMissingText(SDCPP_MISSING));
  });

  it("does not say that nothing fits of one that only just does (FS-13)", () => {
    const klein = { id: "klein", name: "Klein", fit: { ...fit("wont-fit", 8.9), usableGb: 9.6 } };
    const html = renderToStaticMarkup(<EmptyPickNote kind="image" rows={[sdxl, klein]} jobs={["pictures"]} />);
    expect(html).toContain("Klein runs here with little memory to spare: it needs about 8.9 GB of the 9.6 GB a model can use on this computer. Close large apps first.");
    expect(html).not.toContain("fits this computer well");
  });

  it("is silent when one fits", () => {
    expect(renderToStaticMarkup(<EmptyPickNote kind="image" rows={[{ ...sdxl, fit: fit("fits", 9) }]} jobs={["pictures"]} />)).toBe("");
  });
});
