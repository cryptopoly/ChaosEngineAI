/**
 * The Variations panel as it renders: rows by picture, tiles and their marks and actions, placeholders for a running
 * run, the How many popover with its time and memory, and Start off with the reason (no model, the lead, a lock, the
 * take limit). The estimate is a stand-in so the time line can be read.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardEstimate } from "../../../../api/storyboard";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const estimated = vi.hoisted(() => ({ value: null as StoryboardEstimate | null }));
vi.mock("../useVariationEstimate", () => ({ useVariationEstimate: () => ({ estimate: estimated.value, loading: false }) }));

import { LeadHoldProvider } from "../../lead/LeadHold";
import { MoreVariationsDialog, ShotVariations, VariationsButton, type ShotVariationsProps } from "../index";
import { batch, fourTakes, project, shot, take } from "./fixtures";

const noop = () => undefined;
const story = (extra: Partial<ShotVariationsProps["story"]> = {}): ShotVariationsProps["story"] => ({
  op: vi.fn(async () => true),
  startBatch: vi.fn(async () => true),
  batch: null,
  batchProgress: null,
  busy: false,
  ...extra,
});
const estimate = (extra: Partial<StoryboardEstimate> = {}): StoryboardEstimate => ({
  what: "more-stills", shots: 1, stills: 4, clips: 0, seconds: 360, peakGb: 21, totalGb: 21, diskMb: 40, basis: "measured",
  missing: [], imageModel: "x", videoModel: null, room: "fits", ...extra,
});

function render(props: Partial<ShotVariationsProps> = {}, hold: string | null = null) {
  const s = props.shot ?? fourTakes();
  const p = props.project ?? project([s]);
  return renderToStaticMarkup(
    <LeadHoldProvider value={hold}>
      <ShotVariations projectId={p.id} project={p} shot={s} number={1} story={story()} onClose={noop} {...props} />
    </LeadHoldProvider>,
  );
}

const startButton = /<button type="button" class="primary-button"( disabled="")?[^>]*>Start<\/button>/;

describe("the Variations panel", () => {
  it("is a modal dialog named after the shot", () => {
    const html = render();
    expect(html).toContain('role="dialog"');
    expect(html).toContain('aria-modal="true"');
    expect(html).toMatch(/aria-labelledby="variations-s1-title"/);
    expect(html).toContain('<h3 id="variations-s1-title">Shot 1 · Variations</h3>');
    expect(html).toContain("4 takes. Use this puts one in the film.");
    // One Close, in the head that stays in view while the dialog scrolls.
    expect(html.match(/aria-label="Close"|>Close<\/button>/g)).toEqual(['aria-label="Close"']);
  });

  it("shows one row per picture with the clips made from it", () => {
    const html = render();
    expect(html).toMatch(/<li class="variations__row" aria-label="Picture 1">/);
    expect(html).toMatch(/<li class="variations__row" aria-label="Picture 3">/);
    // Picture 1 has two clips; the tiles are groups named for screen readers.
    expect(html).toContain('role="group" aria-label="Clip 2"');
    expect(html).toContain('aria-label="Picture 1, clip 2: open large"');
    expect(html).toContain("No clip yet");
  });

  it("marks what the film uses and offers no Use this or Discard on it", () => {
    const html = render();
    expect(html.match(/<span class="badge accent">In the film<\/span>/g)?.length).toBe(2);
    expect(html).not.toContain('aria-label="Discard Picture 1, clip 1"');
    expect(html).toContain('aria-label="Discard Picture 1, clip 2"');
    expect(html).toContain('aria-label="Discard Picture 3"');
    expect(html.match(/>Use this<\/button>/g)?.length).toBe(3);
    expect(html).toContain("Discard the others");
  });

  it("marks New what the last run made and nothing else", () => {
    const s = fourTakes();
    const html = render({ shot: s, project: project([s], [batch("more-clips", [{ state: "done", takeId: "t3" }], { state: "done" })], "p-new") });
    expect(html.match(/<span class="badge success">New<\/span>/g)?.length).toBe(1);
    expect(html).toContain('aria-label="Picture 1, clip 2, New: open large"');
  });

  it("says the film leaves the shot out while the take in use is a picture with no clip, and offers its clip", () => {
    const html = render({ shot: fourTakes({ activeTake: "t4" }) });
    expect(html).toContain("This picture has no clip yet. The film leaves this shot out until one is made.");
    expect(html).toContain(">Make its clip</button>");
  });

  it("shows the steps of a running run where they will land", () => {
    const run = batch("more-stills", [{ state: "running", variation: 1 }, { state: "queued", variation: 2 }]);
    const html = render({ story: story({ batch: run }) });
    // Counted within the run, as the run bar and the card count it.
    expect(html).toMatch(/<li class="variations__row" aria-label="Picture 1 of 2">/);
    expect(html).toContain('role="group" aria-label="Picture 2 of 2"');
    expect(html).toContain("Making…");
    expect(html).toContain("Waiting");
  });

  it("puts a failed step's reason and Try again in its place", () => {
    const run = batch("more-clips", [{ state: "failed", variation: 1, code: "out-of-memory" }]);
    const html = render({ story: story({ batch: run }) });
    expect(html).toContain("Did not render");
    expect(html).toContain(">Try again</button>");
  });

  it("is a plain section, not a dialog, in the Board's side column", () => {
    const html = render({ compact: true });
    expect(html).toContain('<section class="variations variations--compact"');
    expect(html).not.toContain('role="dialog"');
    expect(html).not.toContain(">Close</button>");
  });
});

describe("the How many popover", () => {
  it("offers 1, 2 or 4 with four pictures chosen, the time for that many, and the memory", () => {
    estimated.value = estimate();
    const html = render({ start: { action: "more-stills" } });
    expect(html).toContain("<legend class=\"preset-row-label\">How many?</legend>");
    expect(html.match(/type="radio" class="variations-popover__radio"/g)?.length).toBe(3);
    expect(html).toMatch(/checked="" value="4"/);
    expect(html).toContain("About 6 min for 4. Each variation adds the same time again.");
    expect(html).toMatch(/Needs about 21(\.0)? GB while it runs\./);
    expect(html.match(startButton)?.[1]).toBeUndefined();
  });

  it("asks two clips from the picture asked for, with Draft or Full size chosen from the size the take was made at", () => {
    estimated.value = estimate({ what: "more-clips", seconds: 120 });
    const s = fourTakes();
    const html = render({
      shot: s,
      start: { action: "more-clips", takeId: "t2" },
      target: { width: 1280, height: 720 },
      draftSize: { width: 640, height: 360 },
      quality: { t2: { pass: "final", draft: false, still: { width: 1280, height: 720 }, clip: { width: 640, height: 360 }, stillStale: false, clipStale: false } },
    });
    expect(html).toContain("More clips from this picture");
    expect(html).toContain("From Picture 2");
    expect(html).toMatch(/checked="" value="2"/);
    expect(html).toMatch(/<input type="radio" name="variations-s1-more-size" checked=""\/>Draft 640 × 360/);
    expect(html).toContain("A draft is a sketch.");
    expect(html).toContain("About 2 min for 2.");
  });

  it("keeps Start off with the reason when no model is installed", () => {
    estimated.value = estimate({ missing: ["Install a picture model in Image Studio first."] });
    const html = render({ start: { action: "more-stills" } });
    expect(html.match(startButton)?.[1]).toBe(' disabled=""');
    expect(html).toContain("Install a picture model in Image Studio first.");
  });

  it("keeps Start off with the sentence the backend would refuse the request with", () => {
    const refusal = "Shot 1 has no picture yet. Make its picture first, then ask for more clips.";
    estimated.value = estimate({ what: "more-clips", refusal });
    const html = render({ start: { action: "more-clips" } });
    expect(html.match(startButton)?.[1]).toBe(' disabled=""');
    expect(html).toContain(`<p class="variations-popover__reason" role="note">${refusal}</p>`);
  });

  it("keeps Start and More pictures off while the lead holds the project", () => {
    estimated.value = estimate();
    const reason = "The lead is working on this project.";
    const html = render({ start: { action: "more-stills" } }, reason);
    expect(html.match(startButton)?.[1]).toBe(' disabled=""');
    expect(html).toContain(`<p class="variations-popover__reason" role="note">${reason}</p>`);
    expect(html).toMatch(/<button type="button" class="secondary-button" disabled="" title="The lead is working on this project.">.*More pictures<\/button>/);
  });

  it("keeps Start off on a locked shot and past the take limit", () => {
    estimated.value = estimate();
    const locked = render({ shot: fourTakes({ locked: true }), start: { action: "more-stills" } });
    expect(locked).toContain("Shot 1 is locked. Unlock it to make variations.");
    expect(locked.match(startButton)?.[1]).toBe(' disabled=""');
    const many = shot(Array.from({ length: 48 }, (_, i) => take(`t${i}`, i, `p${i}`, null)));
    const full = render({ shot: many, start: { action: "more-stills" } });
    expect(full).toContain("Shot 1 has 48 takes. A shot holds 50. Discard some first.");
  });
});

describe("the Variations button and the several-shots dialog", () => {
  it("counts the takes and is not there before the first", () => {
    expect(renderToStaticMarkup(<VariationsButton shot={fourTakes()} onOpen={noop} />)).toContain(">Variations · 4</button>");
    expect(renderToStaticMarkup(<VariationsButton shot={shot([])} onOpen={noop} />)).toBe("");
  });

  it("covers every unlocked shot it works on, opens on the action asked for, and gives the total time", () => {
    estimated.value = estimate({ seconds: 600 });
    const a = fourTakes();
    const b = { ...fourTakes(), id: "s2", locked: true };
    const c = { ...fourTakes(), id: "s3" };
    const p = project([a, b, c]);
    const html = renderToStaticMarkup(
      <MoreVariationsDialog project={p} shotIds={[]} story={{ startBatch: vi.fn(), batch: null, busy: false }} onClose={noop} action="more-clips" />,
    );
    expect(html).toContain("Variations for every shot");
    expect(html).toContain("2 of 3 shots.");
    expect(html).toMatch(/<input type="radio" name="variations-many-what" checked=""\/>Clips, from the picture each shot uses/);
    expect(html).toMatch(/checked="" value="2"/);
    expect(html).toContain("About 10 min for 4.");
    expect(html).toContain("Each variation is made at the size of the take it varies.");
  });
});
