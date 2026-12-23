import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardBatchRecord, StoryboardProject, StoryboardShot, StoryboardTake } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { BatchBar, batchProgressText } from "../BatchBar";
import { ShotEditorDrawer } from "../ShotEditorDrawer";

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

  it("says how many shots did not render while the run goes on, and nothing when none failed", () => {
    const failed = (shotId: string, kind: "still" | "clip") => ({ ...r(shotId, kind, "failed"), error: "x" });
    const html = renderToStaticMarkup(
      <BatchBar batch={record([failed("a", "still"), failed("a", "clip"), r("b", "still", "running")])} onCancel={noop} />,
    );
    expect(html).toContain("1 shot did not render. Its card says why and what to do.");
    expect(renderToStaticMarkup(<BatchBar batch={record([r("a", "still", "running")])} onCancel={noop} />)).not.toContain("did not render");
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
