/**
 * Where variations show outside their panel: the large viewer's footer for a take, Compare opened on two chosen
 * takes, the run bar of a variations run and the runs waiting behind it, the page following the running run, and a
 * variations run leaving the shots' own status alone.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import i18n from "i18next";
import { BatchBar, batchProgressText } from "../../BatchBar";
import { MediaViewer, shotViewerItems, viewerFooterActions, type ViewerTakeActions } from "../../MediaViewer";
import { batchProgress, followedBatch, liveShotStates, runLostFiles, variationSourcesGone, waitingBatchCount, waitingRuns } from "../../storyboardLogic";
import { TakeCompare } from "../../TakeCompare";
import { batch, fourTakes } from "./fixtures";
import type { StoryboardShot } from "../../../../types";

const noop = () => undefined;
const t = i18n.getFixedT("en", "studio") as unknown as (key: string, options: Record<string, unknown>) => string;

describe("the large viewer's footer for a take", () => {
  const shot = fourTakes();
  const actions: ViewerTakeActions = { activeTake: "t1", onUse: noop, onMoreClips: noop, fromPicture: true, onMorePictures: noop, onDiscard: noop };
  const view = (takeId: string, extra: Partial<ViewerTakeActions> = {}) => {
    const list = shotViewerItems(shot, (n) => `Take ${n}`, takeId);
    return renderToStaticMarkup(<MediaViewer projectId="p" items={list.items} start={list.start} onClose={noop} takeActions={{ ...actions, ...extra }} />);
  };

  it("offers Use this, More clips from this picture, More pictures and Discard on a take not in use", () => {
    expect(viewerFooterActions({ takeId: "t3", hasStill: true }, actions)).toEqual(["use", "more-clips", "more-pictures", "discard"]);
    const html = view("t3");
    expect(html).toContain('<div class="media-viewer__footer" role="group" aria-label="This take">');
    expect(html).toContain(">Use this</button>");
    expect(html).toContain(">More clips from this picture</button>");
    expect(html).toContain(">Discard</button>");
  });

  it("says In the film on the take in use, with no Use this or Discard", () => {
    expect(viewerFooterActions({ takeId: "t1", hasStill: true }, actions)).toEqual(["in-film", "more-clips", "more-pictures"]);
    const html = view("t1");
    expect(html).toContain('<span class="badge accent">In the film</span>');
    expect(html).not.toContain(">Use this</button>");
    expect(html).not.toContain(">Discard</button>");
  });

  it("has no footer for a picture that is not a take (the cast, the Board's list), and no More clips from a take with no picture", () => {
    expect(viewerFooterActions({}, actions)).toEqual([]);
    expect(viewerFooterActions({ takeId: "t3" }, undefined)).toEqual([]);
    expect(viewerFooterActions({ takeId: "t9", hasStill: false }, actions)).toEqual(["use", "more-pictures", "discard"]);
    const cast = renderToStaticMarkup(<MediaViewer projectId="p" items={[{ rel: "media/cast/a.png", kind: "still", label: "Mara" }]} onClose={noop} takeActions={actions} />);
    expect(cast).not.toContain("media-viewer__footer");
  });

  it("keeps the making buttons off with the reason while the lead holds the project", () => {
    const html = view("t3", { makeOff: "The lead is working on this project." });
    expect(html).toMatch(/<button type="button" class="secondary-button" disabled="" title="The lead is working on this project.">More pictures<\/button>/);
    expect(html).toMatch(/<button type="button" class="primary-button">Use this<\/button>/);
  });
});

describe("Compare on two chosen takes", () => {
  it("opens on the pair asked for, and on its own pair when the ask is not two takes of the shot", () => {
    const shot = fourTakes();
    const html = (pair: [string, string] | null) =>
      renderToStaticMarkup(<TakeCompare projectId="p" shot={shot} number={1} onPick={noop} onClose={noop} pair={pair} />);
    const shown = (markup: string) => [...markup.matchAll(/<option value="(t\d)"[^>]*selected=""/g)].map((m) => m[1]);
    expect(shown(html(["t2", "t3"]))).toEqual(["t2", "t3"]);
    expect(shown(html(["t2", "t2"]))).toContain("t1");
    expect(shown(html(["t2", "gone"]))).toContain("t1");
  });
});

describe("the run bar of a variations run", () => {
  it("counts pictures or clips, naming the shot when the run covers several", () => {
    const one = batch("more-stills", [{ state: "done", takeId: "a" }, { state: "running" }, { state: "queued" }, { state: "queued" }]);
    expect(batchProgressText(t, batchProgress(one)!)).toBe("Picture 2 of 4");
    const two = batch("more-clips", [{ state: "done", takeId: "a" }, { state: "done", takeId: "b" }, { shotId: "s2", state: "running" }, { shotId: "s2", state: "queued" }]);
    // Each shot's variations are counted on their own, as its card and its panel count them.
    expect(batchProgressText(t, batchProgress(two)!)).toBe("Shot 2 of 2 · Clip 1 of 2");
  });

  it("is titled Making variations, says how many runs wait, and sends failures to the panel", () => {
    const run = batch("more-stills", [{ state: "failed", code: "out-of-memory" }, { state: "running" }]);
    const html = renderToStaticMarkup(<BatchBar batch={run} onCancel={noop} waiting={2} />);
    expect(html).toContain("<strong>Making variations</strong>");
    expect(html).toContain("2 more runs waiting");
    expect(html).toContain("1 variation did not render. The shot&#x27;s Variations panel says why.");
    expect(renderToStaticMarkup(<BatchBar batch={run} onCancel={noop} waiting={1} />)).toContain("1 more run waiting");
    expect(renderToStaticMarkup(<BatchBar batch={run} onCancel={noop} />)).not.toContain("waiting");
  });

  it("can cancel the runs waiting behind it", () => {
    const run = batch("more-stills", [{ state: "running" }]);
    const one = renderToStaticMarkup(<BatchBar batch={run} onCancel={noop} waiting={1} onCancelWaiting={noop} />);
    expect(one).toContain(">Cancel the waiting run</button>");
    expect(one).toContain(">Stop the rest</button>");
    expect(renderToStaticMarkup(<BatchBar batch={run} onCancel={noop} waiting={2} onCancelWaiting={noop} />)).toContain(">Cancel the 2 waiting runs</button>");
    expect(renderToStaticMarkup(<BatchBar batch={run} onCancel={noop} waiting={0} onCancelWaiting={noop} />)).not.toContain("waiting run");
  });
});

describe("following the running run when another waits behind it", () => {
  const making = batch("more-stills", [{ state: "running" }], { id: "b1" });
  const behind = batch("more-clips", [{ state: "queued" }], { id: "b2", state: "queued" });

  it("keeps the one making steps and counts the ones waiting", () => {
    expect(followedBatch([making, behind], making)?.id).toBe("b1");
    // A second request answered with its own (waiting) run: the page stays on the one running.
    expect(followedBatch([making, behind], behind)?.id).toBe("b1");
    expect(waitingBatchCount([making, behind], "b1")).toBe(1);
    expect(waitingBatchCount([making], "b1")).toBe(0);
    expect(waitingBatchCount(undefined, null)).toBe(0);
    expect(waitingRuns([making, behind], "b1").map((b) => b.id)).toEqual(["b2"]);
    expect(waitingRuns([making, behind, { ...behind, id: "b3", state: "cancelled" as const }], "b1", new Set(["b2"]))).toEqual([]);
  });

  it("moves to the next in turn when the running one ends, and keeps a finished one shown when none is left", () => {
    const ended = { ...making, state: "done" as const };
    const started = { ...behind, state: "running" as const };
    expect(followedBatch([ended, started], ended)?.id).toBe("b2");
    expect(followedBatch([ended, behind], ended)?.id).toBe("b2");
    expect(followedBatch([ended], ended)).toEqual(ended);
    // Started but not in the list yet (a read that left before it): keep following it.
    const fresh = batch("more-stills", [{ state: "queued" }], { id: "b3" });
    expect(followedBatch([ended], fresh)?.id).toBe("b3");
  });

  it("leaves the shots' own status alone during a variations run", () => {
    expect(liveShotStates(making).size).toBe(0);
    expect(liveShotStates(batch("still", [{ state: "running" }])).get("s1")).toBe("running");
  });
});

describe("a paused variations run whose source picture was discarded (B1505)", () => {
  const shots = [{ id: "s1", startFrom: "generate", takes: [{ id: "t1", still: "media/s1/t1/still.png" }] }] as unknown as StoryboardShot[];
  const paused = (fromTake: string) =>
    batch("more-clips", [{ state: "done", takeId: "t9" }, { state: "queued", fromTake }], { id: "bp", state: "paused" });

  it("is not followed as resumable once every waiting step's picture is gone", () => {
    expect(variationSourcesGone(paused("t1"), shots)).toBe(false);
    expect(variationSourcesGone(paused("gone"), shots)).toBe(true);
    expect(followedBatch([paused("t1")], null, shots)?.id).toBe("bp");
    expect(followedBatch([paused("gone")], null, shots)).toBeNull();
    expect(followedBatch([paused("gone")], paused("gone"), shots)).toBeNull();
    expect(followedBatch([paused("gone")], null)?.id).toBe("bp"); // no shots given: as before
  });

  it("is not resumable once the shot no longer makes its own picture (B1506)", () => {
    const pictures = batch("more-stills", [{ state: "queued" }], { id: "bs", state: "paused" });
    expect(variationSourcesGone(pictures, shots)).toBe(false);
    expect(variationSourcesGone(pictures, [{ ...shots[0], startFrom: "previous-shot" }])).toBe(true);
    expect(variationSourcesGone(paused("t1"), [{ ...shots[0], startFrom: "upload" }])).toBe(true);
  });

  it("is not resumable once the shot has lost its files, as the backend reads it (B1512)", () => {
    const pictures = batch("more-stills", [{ state: "queued" }], { id: "bs", state: "paused" });
    const missing = [{ ...shots[0], status: "missing" }] as StoryboardShot[];
    expect(variationSourcesGone(paused("t1"), missing)).toBe(true);
    expect(variationSourcesGone(pictures, missing)).toBe(true);
    // Followed all the same (ST-7): its bar says so and offers to clear it, instead of leaving it on the record unseen.
    expect(runLostFiles(paused("t1"), missing)).toBe(true);
    expect(followedBatch([paused("t1")], null, missing)?.id).toBe("bp");
    expect(runLostFiles(paused("t1"), shots)).toBe(false);
    expect(runLostFiles(paused("gone"), shots)).toBe(false);
  });
});
