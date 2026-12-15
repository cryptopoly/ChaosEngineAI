/**
 * The studio flow design review (2026-12-15): people the shots name who are not in the cast (M1), a render you left
 * on the Projects list and on the other step (M2), the run bar in the steps' words with what a paused run will make
 * (M3), and the tile whose "Make at full size" sat on its name (m1). Drawn to markup; translations are the defaults.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardGuide, StoryboardProject } from "../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { PausedBatchBar } from "../../PausedBatchBar";
import { renderText } from "../../ProjectCard";
import { cardStatus, renderOf } from "../../useStoryboardProjects";
import type { UseStoryboardResult } from "../../useStoryboard";
import { batch, shot, take } from "../../variations/__tests__/fixtures";
import { defaultPictureCount, makingSlots } from "../pictures/makingLogic";
import { FlowTile, MakingTile, RunStrip } from "../pictures/parts";
import { nameList, uncastNames, uncastShotIds } from "../shots/uncastLogic";

const t = ((key: string, options: Record<string, unknown> = {}) =>
  String(options.defaultValue ?? key).replace(/\{(\w+)\}/g, (match, name: string) => (name in options ? String(options[name]) : match))) as never;

function film(over: { brief?: string; name?: string; characters?: { id: string; name: string }[]; styles?: { id: string; name: string; description: string }[]; shots: { title?: string; stillPrompt?: string; motionPrompt?: string }[] }) {
  return {
    name: over.name ?? "The Swarm",
    plan: { brief: over.brief ?? "" },
    references: {
      characters: (over.characters ?? []).map((c) => ({ ...c, description: "", images: [] })),
      places: [],
      styles: (over.styles ?? []).map((s) => ({ ...s, images: [] })),
    },
    shots: over.shots.map((s, i) => ({ id: `s${i + 1}`, title: "", stillPrompt: "", motionPrompt: "", ...s })),
  } as unknown as StoryboardProject;
}

describe("people the shots name who are not in the cast (review M1)", () => {
  const swarm = {
    brief: "Ada, a young beekeeper, and Felix, her old neighbour, take a swarm from his apple tree.",
    shots: [
      { title: "Ada Lifts the Swarm", stillPrompt: "Ada lifts the swarm from the branch, golden hour, Kodak film." },
      { title: "Ada's hands", stillPrompt: "Close on Ada's gloved hands as bees climb over them." },
      { title: "The old neighbour", stillPrompt: "Felix watches from the gate, smiling." },
      { title: "Orchard", stillPrompt: "An empty orchard at dusk." },
    ],
  };

  it("finds the names the brief and the shots use, with the shots that name them", () => {
    expect(uncastNames(film(swarm))).toEqual([
      { name: "Ada", shotIds: ["s1", "s2"] },
      { name: "Felix", shotIds: ["s3"] },
    ]);
    expect(uncastShotIds(film(swarm), uncastNames(film(swarm)))).toEqual(["s1", "s2", "s3"]);
  });

  it("leaves out the cast, the film's own name, the style's words and a word one shot uses that the brief does not", () => {
    expect(uncastNames(film({ ...swarm, characters: [{ id: "r1", name: "Ada" }] })).map((n) => n.name)).toEqual(["Felix"]);
    const styled = film({ ...swarm, shots: [...swarm.shots, { stillPrompt: "Bees in the light, Kodak film." }], styles: [{ id: "st", name: "", description: "Shot on Kodak stock" }] });
    expect(uncastNames(styled).map((n) => n.name)).toEqual(["Ada", "Felix"]);
    expect(uncastNames(film({ shots: [{ stillPrompt: "A street in Victorian London." }] }))).toEqual([]);
  });

  it("finds a name the writer gave that the brief never used, once two shots use it", () => {
    const elf = film({
      brief: "A trailer about a young mystical elf.",
      name: "The Greatest Movie",
      shots: [{ stillPrompt: "Elara walks through the misty gorge." }, { stillPrompt: "The beasts chase Elara through the forest." }],
    });
    expect(uncastNames(elf)).toEqual([{ name: "Elara", shotIds: ["s1", "s2"] }]);
  });

  it("joins the names in the app's language", () => {
    expect(nameList(["Ada", "Felix"], "en")).toBe("Ada and Felix");
    expect(nameList(["Ada"], "en")).toBe("Ada");
  });
});

describe("a render on the Projects list (review M2)", () => {
  const guide = (code: string) => ({ stages: { current: "clips", stages: [{ id: "clips", applies: true, short: { code, n: 3, total: 7 } }] } }) as unknown as StoryboardGuide;

  it("reads the render from the step bar and never says By hand during one", () => {
    expect(renderOf(guide("paused"))).toEqual({ step: "clips", state: "paused", n: 3, total: 7 });
    expect(renderOf(guide("count"))).toBeNull();
    expect(cardStatus({ exported: false, render: renderOf(guide("making")) })).toBe("render");
    expect(cardStatus({ exported: false, render: null })).toBe("byHand");
    expect(renderText(t, { step: "clips", state: "making", n: 3, total: 7 })).toBe("Making clips, 3 of 7");
    expect(renderText(t, { step: "clips", state: "paused", n: 3, total: 7 })).toBe("Clips paused, 3 of 7 made");
    expect(renderText(t, { step: "pictures", state: "paused", n: 1, total: 4 })).toBe("Pictures paused, 1 of 4 made");
  });
});

describe("the run bar and the rows while a run is live (review M2, M3)", () => {
  const pausedClips = batch("clip", [
    { kind: "clip", state: "done", shotId: "s1" },
    { kind: "clip", state: "queued", shotId: "s2" },
    { kind: "clip", state: "queued", shotId: "s3" },
  ], { state: "paused", pauseReason: "restart" });
  const story = (b = pausedClips) => ({ batch: b, batchProgress: null, busy: false, resumeBatch: vi.fn(), cancelBatch: vi.fn() }) as unknown as UseStoryboardResult;

  it("names a paused run by what it makes, with what Resume will make and Stop the rest", () => {
    const html = renderToStaticMarkup(<PausedBatchBar batch={pausedClips} onResume={vi.fn()} onCancel={vi.fn()} />);
    expect(html).toContain("<strong>Clips paused</strong>");
    expect(html).toContain("1 of 3 clips made, 2 to make");
    expect(html).toContain(">Stop the rest</button>");
    expect(html).not.toContain("Cancel batch");
  });

  it("shows the run in full on its own step and as one line that opens it on the other", () => {
    const own = renderToStaticMarkup(<RunStrip story={story()} hold={null} step="clips" onTab={vi.fn()} />);
    expect(own).toContain("Clips paused");
    expect(own).toContain(">Resume</button>");
    const other = renderToStaticMarkup(<RunStrip story={story()} hold={null} step="pictures" onTab={vi.fn()} />);
    expect(other).toContain("Clips paused: 2 to make");
    expect(other).toContain(">Go to Clips</button>");
    expect(other).not.toContain(">Resume</button>");
  });

  it("shows the shots a paused run will make as waiting tiles", () => {
    const slots = makingSlots([pausedClips], { id: "s2" }, "clip");
    expect(slots).toEqual([{ key: "b1:clip:1", state: "paused", variation: null }]);
    expect(makingSlots([pausedClips], { id: "s1" }, "clip")).toEqual([]);
    expect(renderToStaticMarkup(<MakingTile slot={slots[0]} name="Clip 1" />)).toContain("Waiting: paused");
  });
});

describe("tiles and counts (review m1, m10)", () => {
  it("puts Make at full size above the tile's name, not on it", () => {
    const html = renderToStaticMarkup(
      <FlowTile projectId="p" take={take("t1", 1, null, "c1")} kind="clip" name="Clip 1 · from picture 1" picked={false}
        tools={<button type="button">Make at full size</button>} onPick={vi.fn()} onOpen={vi.fn()} />,
    );
    expect(html).toContain('<span class="flow-tile__extra"><button type="button">Make at full size</button></span>');
    expect(html.indexOf("flow-tile__extra")).toBeGreaterThan(html.indexOf("flow-tile__label"));
  });

  it("offers 2 more pictures first when the row's picture uses a reference picture, else 4", () => {
    const withRef = { references: { characters: [{ id: "r1", name: "Mara", description: "", images: [{ path: "m.png", hash: "h" }] }], places: [], styles: [] } } as unknown as StoryboardProject;
    expect(defaultPictureCount(withRef, shot([], { referenceImages: ["r1"] }))).toBe(2);
    expect(defaultPictureCount(withRef, shot([], { referenceImages: [] }))).toBe(4);
  });
});
