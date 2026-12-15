import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardBatchRecord, StoryboardProject, StoryboardShot, StoryboardTake } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { BatchBar, batchProgressText } from "../BatchBar";
import { lastFailure } from "../StoryboardTab";
import { ShotCard, type ShotCardProps } from "../ShotCard";
import { ShotEditorDrawer } from "../ShotEditorDrawer";
import { TakesStrip } from "../TakesStrip";
import { fourTakes } from "../variations/__tests__/fixtures";

function take(id: string): StoryboardTake {
  return { id, still: null, clip: null, hashes: {}, settings: {}, measuredSeconds: 4.04, createdAt: 0, origin: "upload", basis: null };
}

function shot(extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id: "s_1", order: 0, title: "Arrival", status: "idle", stillPrompt: "", motionPrompt: "", referenceImages: [],
    startFrom: "generate", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null,
    speed: 1, takes: [], activeTake: null, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
    ...extra,
  };
}

const noop = () => undefined;
function card(overrides: Partial<ShotCardProps> = {}) {
  const props: ShotCardProps = {
    projectId: "abc", shot: shot(), index: 1, count: 3, status: "idle", staleAfter: null, kept: false, failure: null,
    tabbable: true, dragOver: false, disabled: false,
    onRename: noop, onPickTake: noop, onToggleLock: noop, onToggleRedo: noop, onTransition: noop, onMove: noop,
    onEdit: noop, onKeep: noop, onRerun: noop, onRetry: noop, onRemove: noop, onDragStart: noop, onDragEnd: noop,
    onDropOn: noop, onDragOverCard: noop,
    ...overrides,
  };
  return renderToStaticMarkup(<ShotCard {...props} />);
}

describe("ShotCard", () => {
  it("marks a draft take and toggles Choose for final", () => {
    const draft = { ...take("t1"), clip: "media/c.mp4", renderPass: "draft" as const };
    const html = card({ status: "done", shot: shot({ takes: [draft], activeTake: "t1", kept: true }), onToggleKept: noop });
    expect(html).toContain(">Draft</span>");
    expect(html).toMatch(/aria-pressed="true"[^>]*>Choose for final/);
    const plain = card({ status: "done", shot: shot({ takes: [{ ...take("t1"), clip: "media/c.mp4" }], activeTake: "t1" }), onToggleKept: noop });
    expect(plain).not.toContain(">Draft</span>");
    // A take that is already final has nothing to choose, unless the shot is marked (so the mark can come off).
    expect(plain).not.toContain("Choose for final");
    const markedFinal = card({ status: "done", shot: shot({ takes: [{ ...take("t1"), clip: "media/c.mp4" }], activeTake: "t1", kept: true }), onToggleKept: noop });
    expect(markedFinal).toMatch(/aria-pressed="true"[^>]*>Choose for final/);
    const unmarkedDraft = card({ status: "done", shot: shot({ takes: [draft], activeTake: "t1" }), onToggleKept: noop });
    expect(unmarkedDraft).toMatch(/aria-pressed="false"[^>]*>Choose for final/);
    // Nothing to keep before the first take.
    expect(card({ shot: shot(), onToggleKept: noop })).not.toContain("Choose for final");
  });

  it("carries the state class and the status sentence for each state", () => {
    expect(card({ status: "idle" })).toContain("shot-card--idle");
    expect(card({ status: "idle" })).toContain("Not made yet");
    expect(card({ status: "queued", queuePosition: 3 })).toContain("Queued · 3");
    expect(card({ status: "running" })).toContain("Making…");
    expect(card({ status: "missing" })).toContain("Take file missing");
    expect(card({ status: "missing" })).toContain("Relink");
  });

  it("shows the measured length of the active take, not the planned one", () => {
    const clip = { ...take("t1"), clip: "media/shots/s_1/t1/clip.mp4" };
    const html = card({ status: "done", shot: shot({ status: "done", takes: [clip], activeTake: "t1" }) });
    expect(html).toContain("shot-card--done");
    expect(html).toContain("Done · 4.0 s");
  });

  it("says Still only for a take with no clip, shows the prompt line and the cast chips", () => {
    const still = { ...take("t1"), still: "media/shots/s_1/t1/still.png" };
    const html = card({ status: "done", castNames: ["Mara"], shot: shot({ status: "done", takes: [still], activeTake: "t1", stillPrompt: "A lighthouse at dusk" }) });
    expect(html).toContain("Still only");
    expect(html).not.toContain("Done");
    expect(html).toContain("A lighthouse at dusk");
    expect(html).toContain("Mara");
    expect(card()).toContain("No prompt yet.");
    // Making a new take lives in the menu with the other remakes; the card row keeps Choose for final.
    expect(card()).not.toContain(">New take<");
  });

  it("offers Re-run and Keep on a stale shot until Keep is chosen", () => {
    const stale = shot({ status: "stale", startFrom: "previous-shot" });
    const html = card({ status: "stale", shot: stale, staleAfter: 0 });
    expect(html).toContain("Stale · after shot 1");
    expect(html).toContain("Re-run");
    expect(html).toContain("Hide this warning");
    expect(card({ status: "stale", shot: stale, staleAfter: 0, kept: true })).not.toContain("Re-run");
  });

  it("names the card by its number and title, also with no title", () => {
    expect(card()).toContain('aria-label="Shot 2 · Arrival"');
    expect(card({ shot: shot({ title: "" }) })).toContain('aria-label="Shot 2"');
  });

  it("marks a locked shot with aria-pressed and a Locked badge", () => {
    const html = card({ shot: shot({ locked: true }) });
    expect(html).toContain("shot-card--locked");
    expect(html).toContain('aria-pressed="true"');
    expect(html).toContain("Unlock this shot");
  });

  it("shows technical details and Retry on a failed shot", () => {
    const html = card({ status: "failed", failure: "out of memory" });
    expect(html).toContain("shot-card--failed");
    expect(html).toContain("Details");
    expect(html).toContain("out of memory");
    expect(html).toContain("Retry");
  });

  it("has no transition picker on the first shot and disables Move up there", () => {
    const first = card({ index: 0 });
    expect(first).not.toContain("transition-picker");
    expect(first).toMatch(/disabled=""[^>]*aria-label="Move up"|aria-label="Move up"[^>]*disabled=""/);
    expect(card({ index: 1 })).toContain("transition-picker");
  });

  it("keeps only one card in the tab order", () => {
    expect(card({ tabbable: true })).toContain('tabindex="0"');
    expect(card({ tabbable: false })).toContain('tabindex="-1"');
  });
});

describe("TakesStrip", () => {
  it("is a radio group with the active take checked and only it tabbable", () => {
    const html = renderToStaticMarkup(
      <TakesStrip projectId="abc" takes={[take("t1"), take("t2"), take("t3")]} activeId="t2" onPick={noop} />,
    );
    expect(html).toContain('role="radiogroup"');
    expect(html.match(/role="radio"/g)).toHaveLength(3);
    expect(html.match(/aria-checked="true"/g)).toHaveLength(1);
    expect(html.match(/tabindex="0"/g)).toHaveLength(1);
    expect(html.match(/tabindex="-1"/g)).toHaveLength(2);
    expect(html).toContain("takes-strip__take--active");
  });

  it("renders nothing without takes", () => {
    expect(renderToStaticMarkup(<TakesStrip projectId="abc" takes={[]} activeId={null} onPick={noop} />)).toBe("");
  });

  it("names each take as the Variations panel does, with its short mark on the thumbnail", () => {
    const html = renderToStaticMarkup(<TakesStrip projectId="abc" takes={fourTakes().takes} activeId="t1" onPick={noop} />);
    expect(html).toContain('aria-label="Picture 1, clip 1 · Active take"');
    expect(html).toContain('aria-label="Picture 2, clip 1"');
    expect(html).toContain('aria-label="Picture 1, clip 2"');
    expect(html).toContain('aria-label="Picture 3"');
    expect(html).not.toContain("Take ");
    expect([...html.matchAll(/takes-strip__index">([^<]+)</g)].map((m) => m[1])).toEqual(["1·1", "2·1", "1·2", "3"]);
  });
});

describe("BatchBar", () => {
  const record = (results: StoryboardBatchRecord["results"]): StoryboardBatchRecord => ({
    id: "b_1", what: "both", force: false, state: "running", createdAt: 0, finishedAt: null, results,
  });
  const r = (shotId: string, kind: "still" | "clip", state: StoryboardBatchRecord["results"][number]["state"]) =>
    ({ shotId, kind, state, takeId: null, error: null });

  it("reads 'Shot 3 of 8 · pictures, then clips' while pictures come first, in the steps' words (review M3)", () => {
    const results = [];
    for (let i = 1; i <= 8; i++) results.push(r(`s${i}`, "still", i < 3 ? "done" : i === 3 ? "running" : "queued"));
    for (let i = 1; i <= 8; i++) results.push(r(`s${i}`, "clip", "queued"));
    const html = renderToStaticMarkup(<BatchBar batch={record(results)} onCancel={noop} />);
    expect(html).toContain("Shot 3 of 8 · pictures, then clips");
    expect(html).toContain("<strong>Making pictures and clips</strong>");
    expect(html).toContain(">Stop the rest</button>");
    expect(html).not.toContain("Cancel batch");
    expect(html).toContain("2 of 8 done");
  });

  it("names what it makes in the steps' words, never drafts, the final pass or shots (review M3)", () => {
    const stills = [r("s1", "still", "running")];
    const clips = [r("s1", "clip", "running")];
    const draft = renderToStaticMarkup(<BatchBar batch={{ ...record(stills), what: "still", draft: true }} onCancel={noop} />);
    expect(draft).toContain("<strong>Making pictures</strong>");
    expect(draft).not.toContain("drafts");
    const final = renderToStaticMarkup(<BatchBar batch={{ ...record(clips), what: "final" }} onCancel={noop} />);
    expect(final).toContain("<strong>Making clips</strong>");
    expect(final).not.toContain("Final pass");
    expect(renderToStaticMarkup(<BatchBar batch={record(stills)} onCancel={noop} />)).not.toContain("Making shots");
  });

  it("drops 'then clips' once clips are being made", () => {
    const t = (key: string, options: Record<string, unknown>) => String(options.defaultValue)
      .replace("{n}", String(options.n)).replace("{total}", String(options.total)).replace("{kind}", String(options.kind));
    expect(
      batchProgressText(t, { kind: "clips", done: 1, total: 2, shotNumber: 2, shotCount: 2, thenClips: true }),
    ).toBe("Shot 2 of 2 · clips");
  });
});

describe("lastFailure", () => {
  it("returns the error the last batch recorded for a shot", () => {
    const batches: StoryboardBatchRecord[] = [
      {
        id: "b_1", what: "both", force: false, state: "failed", createdAt: 0, finishedAt: 1,
        results: [{ shotId: "s_1", kind: "clip", state: "failed", takeId: null, error: "out of memory" }],
      },
    ];
    expect(lastFailure(batches, "s_1")).toBe("out of memory");
    expect(lastFailure(batches, "s_2")).toBeNull();
    expect(lastFailure([], "s_1")).toBeNull();
  });
});

describe("ShotEditorDrawer", () => {
  it("is a modal dialog, with no discard question until there are edits to lose", () => {
    const project = {
      references: { characters: [], places: [] },
      shots: [],
    } as unknown as StoryboardProject;
    const html = renderToStaticMarkup(
      <ShotEditorDrawer
        project={project} shot={shot()} index={0} imageGallery={[]} videoGallery={[]}
        busy={false} batchRunning={false} op={async () => true} onMake={noop} onClose={noop}
      />,
    );
    expect(html).toContain('role="dialog"');
    expect(html).toContain('aria-modal="true"');
    expect(html).not.toContain("alertdialog");
  });

  it("offers an end frame picker, and removing it only once one is set", () => {
    const project = { id: "p_1", references: { characters: [], places: [] }, shots: [] } as unknown as StoryboardProject;
    const render = (endImage: string | null) =>
      renderToStaticMarkup(
        <ShotEditorDrawer
          project={project} shot={{ ...shot(), endImage }} index={0} imageGallery={[]} videoGallery={[]}
          busy={false} batchRunning={false} op={async () => true} onMake={noop} onClose={noop}
        />,
      );
    expect(render(null)).toContain("Choose end frame");
    expect(render(null)).not.toContain("Remove end frame");
    const withEnd = render("media/s_1/end-1.png");
    expect(withEnd).toContain("Change end frame");
    expect(withEnd).toContain("Remove end frame");
  });

  it("attaches a vocal for lip sync, and removing it only once one is set", () => {
    const project = { id: "p_1", references: { characters: [], places: [] }, shots: [] } as unknown as StoryboardProject;
    const render = (vocalClip: string | null) =>
      renderToStaticMarkup(
        <ShotEditorDrawer
          project={project} shot={{ ...shot(), vocalClip }} index={0} imageGallery={[]} videoGallery={[]}
          busy={false} batchRunning={false} op={async () => true} onMake={noop} onClose={noop}
        />,
      );
    expect(render(null)).toContain("Vocal for lip sync");
    expect(render(null)).toContain("Attach vocal");
    expect(render(null)).not.toContain("Remove vocal");
    const withVocal = render("media/s_1/vocal-1.wav");
    expect(withVocal).toContain("Change vocal");
    expect(withVocal).toContain("Remove vocal");
    expect(withVocal).toContain("Start in the vocal (s)");
    expect(withVocal).toContain("Default (1)");
    expect(render(null)).not.toContain("Start in the vocal");
  });

  it("offers the vocal start, the sung switch and 3 default takes for a sung vocal (FU-373, D-110)", () => {
    const project = { id: "p_1", references: { characters: [], places: [] }, shots: [] } as unknown as StoryboardProject;
    const html = renderToStaticMarkup(
      <ShotEditorDrawer
        project={project}
        shot={{ ...shot(), vocalClip: "media/s_1/vocal-1.wav", vocalStart: 12.4, vocalSinging: true, vocalTakes: null }}
        index={0} imageGallery={[]} videoGallery={[]} busy={false} batchRunning={false} op={async () => true}
        onMake={noop} onClose={noop}
      />,
    );
    expect(html).toContain('value="12.4"');
    expect(html).toContain("Sung vocal");
    expect(html).toContain("Default (3)");
    expect(html).toContain("4 (best quality)");
  });

  it("names a character with no name as unnamed, never by its id, and offers to name or remove an empty one", () => {
    const empty = { id: "r_afab83e9", name: "", description: "", images: [] };
    const described = { id: "r_b", name: "", description: "an elf in a green cloak", images: [] };
    const project = { id: "p_1", references: { characters: [empty, described], places: [] }, shots: [] } as unknown as StoryboardProject;
    const html = renderToStaticMarkup(
      <ShotEditorDrawer
        project={project} shot={{ ...shot(), referenceImages: ["r_b"] }} index={0} imageGallery={[]} videoGallery={[]}
        busy={false} batchRunning={false} op={async () => true} onMake={noop} onClose={noop}
      />,
    );
    expect(html).not.toMatch(/>[^<]*r_afab83e9/); // never shown as text
    expect(html).not.toMatch(/>[^<]*r_b</);
    expect(html).toContain("In this shot: Unnamed character");
    expect(html).toContain("No name, words or picture yet, so no shot uses it.");
    expect(html.match(/>Name it</g)).toHaveLength(2);
    expect(html.match(/>Remove</g)).toHaveLength(1); // only the empty one
  });

  it("imports footage from this project's takes first, the rest under Other projects and the galleries", () => {
    const made = { ...take("t1"), still: "media/s_2/t1/still.png", clip: "media/s_2/t1/clip.mp4" };
    const project = {
      id: "p_1",
      references: { characters: [], places: [] },
      shots: [shot(), { ...shot(), id: "s_2", takes: [made], activeTake: "t1" }],
    } as unknown as StoryboardProject;
    const image = (artifactId: string, projectId: string | null, shotId: string | null, prompt: string) => ({
      artifactId, projectId, shotId, prompt, imagePath: `/out/${artifactId}.png`, previewUrl: `/p/${artifactId}.png`,
    });
    const gallery = [
      image("a", "p_1", "s_2", "already a take"),
      image("b", "p_1", "s_gone", "from a removed shot"),
      image("c", "p_other", "s_9", "the other film"),
    ] as unknown as Parameters<typeof ShotEditorDrawer>[0]["imageGallery"];
    const html = renderToStaticMarkup(
      <ShotEditorDrawer
        project={project} shot={shot()} index={0} imageGallery={gallery} videoGallery={[]}
        busy={false} batchRunning={false} op={async () => true} onMake={noop} onClose={noop}
      />,
    );
    const own = html.indexOf("From this project");
    const other = html.indexOf("Other projects and the galleries");
    expect(own).toBeGreaterThan(-1);
    expect(other).toBeGreaterThan(own);
    expect(html).toContain("Shot 2, take 1: still and clip");
    expect(html).not.toContain("already a take");
    expect(html.indexOf("from a removed shot")).toBeGreaterThan(own);
    expect(html.indexOf("from a removed shot")).toBeLessThan(other);
    expect(html.indexOf("the other film")).toBeGreaterThan(other);
  });
});
