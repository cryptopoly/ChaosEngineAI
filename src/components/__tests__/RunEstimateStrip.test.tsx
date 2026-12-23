import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { RunEstimateStrip, memoryRisk, type RunEstimateStripProps } from "../RunEstimateStrip";

function strip(overrides: Partial<RunEstimateStripProps> = {}) {
  return renderToStaticMarkup(
    <RunEstimateStrip
      seconds={40}
      peakGb={9}
      totalGb={64}
      diskMb={12}
      basis="estimated"
      risk="safe"
      action={<button type="button">Make track</button>}
      {...overrides}
    />,
  );
}

describe("RunEstimateStrip", () => {
  it("reads time, memory of total and disk in that order, announced politely", () => {
    const html = strip();
    // the live region is the figures only, not the action slot (a button label that changes would be read out)
    expect(html).toContain('<div class="run-estimate__items" aria-live="polite">');
    expect(html).not.toMatch(/<div class="run-estimate run-estimate--\w+" aria-live/);
    const time = html.indexOf("About 40 s");
    const memory = html.indexOf("Peak 9 GB of 64 GB");
    const disk = html.indexOf("Writes 12 MB");
    expect(time).toBeGreaterThan(-1);
    expect(memory).toBeGreaterThan(time);
    expect(disk).toBeGreaterThan(memory);
    expect(html).toContain("Make track");
  });

  it("names no total and shows no green where the graphics card's own memory is not known", () => {
    const html = strip({ peakGb: 11, totalGb: 8, cardMemoryUnknown: true });
    expect(html).toContain("Peak 11 GB<");
    expect(html).not.toContain("of 8 GB");
    expect(html).toContain("run-estimate__item--unknown");
    expect(html).not.toMatch(/item--(safe|caution|danger)/);
    expect(html).toContain("The app cannot read how much memory your graphics card has, so this may not fit.");
    // The page's own warning stays, and there is nothing to say before a model is chosen.
    expect(strip({ peakGb: 60, totalGb: 8, risk: "danger", cardMemoryUnknown: true })).toContain("run-estimate__item--danger");
    expect(strip({ peakGb: null, cardMemoryUnknown: true })).not.toContain("graphics card");
    expect(strip()).not.toContain("graphics card");
  });

  it("formats minutes and gigabytes of disk", () => {
    const html = strip({ seconds: 140, diskMb: 1500 });
    expect(html).toContain("About 2 min 20 s");
    expect(html).toContain("Writes 1.5 GB");
  });

  it("never leaves an unknown value blank", () => {
    const html = strip({ seconds: null, peakGb: null, totalGb: null, diskMb: null, basis: null });
    expect(html).toContain("Time: unknown until the first run");
    expect(html).toContain("Memory: not estimated");
    expect(html).toContain("Disk: not estimated");
    expect(html).not.toContain("run-estimate__basis");
  });

  it("hides unknown figures on request instead of saying \"not estimated\"", () => {
    const html = strip({ hideUnknown: true, diskMb: null });
    expect(html).toContain("About 40 s");
    expect(html).toContain("Peak 9 GB of 64 GB");
    expect(html).not.toContain("Disk: not estimated");
    expect(html).not.toContain("run-estimate__item--disk");
    // memory is the last figure now, so it carries no separator dot
    expect(html).toMatch(/run-estimate__item--memory run-estimate__item--safe run-estimate__item--last/);
    expect(html).not.toMatch(/run-estimate__item--time[^"]*run-estimate__item--last/);

    // On the processor no time is known, and that is said: a card's time stood here beside "works, but slowly".
    expect(strip({ hideUnknown: true, seconds: null, onProcessor: true })).toContain("Slow without a graphics card; the time is not known");
    expect(strip({ hideUnknown: true, onProcessor: true })).not.toContain("Slow without");
    const nothing = strip({ hideUnknown: true, seconds: null, peakGb: null, totalGb: null, diskMb: null, basis: null });
    expect(nothing).not.toContain("run-estimate__item--");
    expect(nothing).not.toContain("unknown");
    expect(nothing).not.toContain("not estimated");
    expect(nothing).toContain("Make track");

    // a known disk figure is still last and shown
    expect(strip({ hideUnknown: true })).toMatch(/run-estimate__item--disk run-estimate__item--last/);
  });

  it("shows the basis chip with its tooltip", () => {
    expect(strip({ basis: "estimated" })).toContain("Estimated");
    const measured = strip({ basis: "measured" });
    expect(measured).toContain(">Measured<");
    expect(measured).toContain("Timed on this machine for this model and preset.");
  });

  it("adds a queue line when another job is running", () => {
    const html = strip({ queue: { what: "Image Studio", secondsLeft: 60 } });
    expect(html).toContain("Image Studio is running, about 1 min left. Yours starts after it.");
    expect(strip({ queue: { what: "", secondsLeft: null, position: 3 } })).toContain("position 3");
    expect(strip()).not.toContain("run-estimate__queue");
  });

  it("renders the acknowledgement checkbox inside the strip only at danger", () => {
    const ack = { checked: false, onChange: () => {} };
    const danger = strip({ risk: "danger", ack, peakGb: 62 });
    expect(danger).toContain("run-estimate--danger");
    expect(danger).toContain('type="checkbox"');
    expect(danger).toContain("Run anyway. I accept that the backend may crash.");
    expect(strip({ risk: "safe", ack })).not.toContain('type="checkbox"');
    expect(strip({ risk: "caution", ack })).toContain("run-estimate--caution");
  });

  it("colours memory by share of total: under 70 % safe, 70 to 92 % caution, above danger", () => {
    expect(memoryRisk(40, 64, "safe")).toBe("safe");
    expect(memoryRisk(45, 64, "safe")).toBe("caution");
    expect(memoryRisk(60, 64, "safe")).toBe("danger");
    expect(memoryRisk(null, 64, "caution")).toBe("caution");
    expect(strip({ peakGb: 50 })).toContain("run-estimate__item--memory run-estimate__item--caution");
  });

  it("never colours the figure against the page's own judgement", () => {
    // 31.1 of 48 GB on a computer without a graphics card: under the 70 %, and the page says it is likely to crash.
    expect(strip({ peakGb: 31.1, totalGb: 48, risk: "danger" })).toContain("run-estimate__item--memory run-estimate__item--danger");
    expect(strip({ peakGb: 31.1, totalGb: 48, risk: "caution" })).toContain("run-estimate__item--memory run-estimate__item--caution");
    expect(strip({ peakGb: 31.1, totalGb: 48, risk: "safe" })).toContain("run-estimate__item--memory run-estimate__item--safe");
    expect(strip({ peakGb: 62, totalGb: 64, risk: "safe" })).toContain("run-estimate__item--memory run-estimate__item--caution");
  });
});
