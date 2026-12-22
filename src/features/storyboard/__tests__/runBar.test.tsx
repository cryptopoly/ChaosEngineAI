import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { StoryboardEstimate } from "../../../api/storyboard";
import { MFLUX_MISSING } from "../../../components/models/__tests__/fixtures";
import { RunBar, type RunBarProps } from "../RunBar";

const noop = () => undefined;
const estimate = (extra: Partial<StoryboardEstimate> = {}): StoryboardEstimate => ({
  what: "both", shots: 3, stills: 2, clips: 3, seconds: 190, peakGb: 12, totalGb: 48, diskMb: 40, basis: "estimated",
  missing: [], imageModel: "Img", videoModel: "Vid", ...extra,
});
const bar = (extra: Partial<RunBarProps> = {}) =>
  renderToStaticMarkup(
    <RunBar missing={3} stills={1} stale={0} unlocked={3} estimate={estimate()} batch={null} running={false} busy={false}
      onMakeMissing={noop} onMakeAll={noop} onCancel={noop} {...extra} />,
  );

describe("Storyboard run bar", () => {
  it("puts the count and the time on Make, and says a still-only shot needs its clip", () => {
    const html = bar();
    expect(html).toContain("Make 3 missing · about 3 min 10 s");
    expect(html).toContain("3 shots need work: 1 has a still and needs its clip");
    expect(html).toContain("Estimated");
  });

  it("names a missing model, keeps the count without a time and holds Make with the reason (FU-474)", () => {
    const html = bar({ estimate: estimate({ seconds: null, peakGb: null, missing: ["No video model is installed."] }) });
    expect(html).toContain("No video model is installed.");
    expect(html).toMatch(/class="primary-button" disabled="" title="No video model is installed.">Make 3 missing</);
    expect(html).toMatch(/disabled="" title="No video model is installed.">Make all unlocked</);
  });

  it("says why a model on the disk is not used in the app's language, in the list and on the buttons", () => {
    const klein = { id: "org/klein", name: "Klein", engineMissing: MFLUX_MISSING };
    const html = bar({ estimate: estimate({ seconds: null, peakGb: null, missing: ["No image model can run yet. Klein is downloaded."], waiting: { image: klein } }) });
    const line = "Klein: This model runs on the mflux engine, which is not installed yet.";
    expect(html).toContain(`<li class="muted-text">${line}</li>`);
    expect(html).toContain(`title="${line}"`);
    expect(html).not.toContain("is downloaded");
  });

  it("holds Make drafts too while a model is missing", () => {
    const html = bar({
      onMakeDrafts: noop,
      estimate: estimate({ missing: ["No image model is installed. Install one under Images > Models to see an estimate."] }),
    });
    expect(html).toMatch(/disabled="" title="No image model is installed\.[^"]*">Make drafts/);
  });

  it("leaves Make live when every model is installed", () => {
    const html = bar();
    expect(html).not.toMatch(/disabled=""[^>]*>Make 3 missing/);
  });

  it("says calmly that the chat model is unloaded for a batch that fits only without it (B1462)", () => {
    const html = bar({ estimate: estimate({ peakGb: 25, totalGb: 51.8, room: "chat-unloads" }) });
    expect(html).toContain("The chat model is unloaded while this renders and loaded again afterwards.");
    expect(html).not.toContain("run-bar--danger");
    expect(bar({ estimate: estimate({ room: "fits" }) })).not.toContain("The chat model is unloaded");
  });

  it("turns red and holds Make until the risk is accepted when it will not fit", () => {
    const html = bar({ estimate: estimate({ peakGb: 47, totalGb: 48 }) });
    expect(html).toContain("run-bar--danger");
    expect(html).toContain("Run anyway. I accept that the backend may crash.");
    expect(html).toMatch(/class="primary-button" disabled="">Make 3 missing/);
  });

  it("names the shots Make leaves out for having no prompt, with a way to write it (review 2026-12-15)", () => {
    const one = bar({ missing: 0, stills: 0, estimate: null, unwritten: [9], onWriteShot: noop });
    expect(one).toContain("Shot 9 has no prompt yet, so Make leaves it out.");
    expect(one).toContain(">Write the prompt<");
    expect(one).not.toContain("Every unlocked shot has a take.");
    expect(bar({ unwritten: [2, 9] })).toContain("Shots 2, 9 have no prompt yet, so Make leaves them out.");
    expect(bar()).not.toContain("no prompt yet");
  });

  it("says when nothing is missing, with no dead Make button or unknown estimate", () => {
    const html = bar({ missing: 0, stills: 0, estimate: null, onMakeDrafts: noop, onFinalPass: noop });
    expect(html).toContain("Every unlocked shot has a take.");
    expect(html).not.toContain("Make missing");
    expect(html).not.toContain("unknown until the first run");
    expect(html).not.toContain("Make drafts");
    expect(html).toContain("Make all unlocked");
    expect(html).toContain("Final pass on 0 chosen shots");
  });
});

describe("Storyboard run bar: draft and final passes", () => {
  const passes = {
    draft: { shots: 3, stills: 3, clips: 3, seconds: 45, stillSeconds: 45, clipSeconds: 150, basis: "estimated" as const,
      imageModel: "Iris-3B Turbo", videoModel: "Vid", width: 1280, height: 720 },
    final: { shots: 1, stills: 1, clips: 1, seconds: 500, stillSeconds: 450, clipSeconds: 50, basis: "estimated" as const,
      imageModel: "Qwen-Image 2.1", videoModel: "Vid", width: 1280, height: 720, assumedAllKept: false },
  };

  it("shows both passes with their times and models", () => {
    const html = bar({ estimate: estimate({ passes }), kept: 1, finalShots: 1, onMakeDrafts: noop, onFinalPass: noop });
    expect(html).toContain("Make drafts · about 45 s");
    expect(html).toContain("Final pass on 1 chosen shot · about 8 min 20 s");
    expect(html).toContain("Quick stills with Iris-3B Turbo at 1280 x 720");
    expect(html).toContain("again with Qwen-Image 2.1");
    expect(html).not.toContain("Use Choose for final");
  });

  it("holds the final pass until a shot is kept, and says how", () => {
    const html = bar({ estimate: estimate({ passes: { ...passes, final: { ...passes.final, assumedAllKept: true } } }),
      kept: 0, finalShots: 0, onMakeDrafts: noop, onFinalPass: noop });
    expect(html).toMatch(/disabled="" title="[^"]*">Final pass on 0 chosen shots</);
    expect(html).toContain("Use Choose for final on a shot to put it in the final pass.");
  });

  it("has exactly one primary: Make drafts when told so, else Make missing", () => {
    const drafts = bar({ estimate: estimate({ passes }), onMakeDrafts: noop, onFinalPass: noop, primary: "drafts" });
    expect(drafts.match(/class="primary-button"/g)).toHaveLength(1);
    expect(drafts).toMatch(/class="primary-button"[^>]*>Make drafts · about 45 s</);
    expect(drafts).toMatch(/class="secondary-button">Make 3 missing/);
    const make = bar({ estimate: estimate({ passes }), onMakeDrafts: noop, onFinalPass: noop, primary: "make" });
    expect(make.match(/class="primary-button"/g)).toHaveLength(1);
    expect(make).toMatch(/class="primary-button">Make 3 missing/);
  });

  it("has no passes row when the screen does not offer them", () => {
    expect(bar()).not.toContain("Make drafts");
  });
});

describe("Run bar: what each way to make makes (review 2026-12-15)", () => {
  const quality = { target: { width: 1920, height: 1080, fps: 30 }, draftSize: { width: 960, height: 540 }, draftShots: [], staleShots: [], takes: {} };
  const pass = (extra: Record<string, unknown>) => ({
    shots: 8, stills: 8, clips: 8, seconds: 600, stillSeconds: 100, clipSeconds: 500, basis: "estimated" as const,
    imageModel: "Img", videoModel: "Vid", width: 1920, height: 1080, ...extra,
  });

  it("states size, model and time on every button under More ways to make", () => {
    const html = bar({
      primary: "drafts", onMakeDrafts: noop, onFinalPass: noop, kept: 2, finalShots: 2, quality,
      estimate: estimate({ passes: {
        draft: pass({ imageModel: "Fast", width: 1344, height: 768, clipWidth: 960, clipHeight: 512, seconds: 120 }),
        final: pass({ imageModel: "Best", stills: 2, clips: 2, seconds: 3600 }),
        all: pass({ stills: 3, clips: 3, seconds: 900 }),
      } }),
    });
    expect(html).toContain("2 stills with Img at 1920 x 1080; 3 clips with Vid at 1920 x 1080 · about 3 min 10 s");
    expect(html).toContain("3 stills with Img at 1920 x 1080; 3 clips with Vid at 1920 x 1080 · about 15 min");
    expect(html).toContain("2 stills with Best at 1920 x 1080; 2 clips with Vid at 1920 x 1080 · about 60 min");
  });

  it("names the shots too long for memory and offers the longest length that fits", () => {
    const tooLong = { shots: [1, 2], shotIds: ["a", "b"], longest: 4, width: 1920, height: 1080 };
    const html = bar({ estimate: estimate({ tooLong }), onShorten: noop });
    expect(html).toContain("Shots 1, 2 are too long to make at 1920 x 1080 on this computer: the longest clip that fits is 4 s.");
    expect(html).toContain("Shorten them to 4 s");
    const none = bar({ estimate: estimate({ tooLong: { ...tooLong, shots: [3], shotIds: ["c"], longest: null } }), onShorten: noop });
    expect(none).toContain("Shot 3 does not fit at 1920 x 1080 on this computer at any length");
    expect(none).not.toContain("Shorten");
  });
});
