/** M7: the model a Studio opens on, and why none is recommended on a small computer. */
import { describe, expect, it } from "vitest";
import type { ModelAdvicePick } from "../../types";
import { MFLUX_MISSING, SDCPP_MISSING } from "../../components/models/__tests__/fixtures";
import { emptyPick, openingModel } from "../openingModel";

const row = (id: string, needGb: number | null, status: string, over: object = {}) => ({ id, fit: { status, needGb }, ...over });
const best = { job: "pictures", pick: "best" } as ModelAdvicePick;
const JOBS = ["pictures"] as const;
const never = () => false;

describe("a computer no model fits well", () => {
  const small = [row("schnell", 11, "wont-fit"), row("sdxl", 9, "wont-fit"), row("turbo", 5.5, "fits", { engineMissing: SDCPP_MISSING })];

  it("names the one an engine keeps away, and the least demanding one that can be used", () => {
    expect(emptyPick(small, JOBS)).toMatchObject({ blocked: { id: "turbo" }, least: { id: "sdxl" } });
    expect(emptyPick(small.slice(0, 2), JOBS)).toMatchObject({ blocked: null, least: { id: "sdxl" } });
    // One that takes more than the one that can be used is no help.
    expect(emptyPick([small[1], row("big", 12, "tight", { engineMissing: SDCPP_MISSING })], JOBS)).toMatchObject({ blocked: null, least: { id: "sdxl" } });
    // An engine the app installs is no reason: such a model is recommended with its engine.
    expect(emptyPick([row("a", 9, "tight", { engineMissing: MFLUX_MISSING })], JOBS)).toMatchObject({ blocked: null, least: { id: "a" } });
  });

  it("never names one that takes more than all the memory there is while another could run", () => {
    const over = { id: "over", fit: { status: "wont-fit", needGb: 8, overTotal: true } }; // 8 GB of system memory; the others count the card's
    expect(emptyPick([over, ...small.slice(0, 2)], JOBS)).toMatchObject({ least: { id: "sdxl" } });
    expect(emptyPick([over], JOBS)).toMatchObject({ least: { id: "over" } });
  });

  it("the Studio opens on the least demanding one, not on the first of the list", () => {
    expect(openingModel(small, JOBS, never)?.id).toBe("sdxl");
    expect(openingModel(small, JOBS, (r) => r.id === "schnell")?.id).toBe("sdxl"); // installed, but it will not fit
  });

  it("says nothing when one is recommended, one fits without a rank, or the fits are not known yet", () => {
    expect(emptyPick([...small, row("pick", 8, "tight", { advice: [best] })], JOBS)).toBeNull();
    expect(emptyPick([...small, row("unranked", 4, "fits")], JOBS)).toBeNull();
    expect(emptyPick([{ id: "a" }, row("b", null, "unknown")], JOBS)).toBeNull();
    expect(openingModel([{ id: "a" }], JOBS, never)).toBeNull();
  });
});
