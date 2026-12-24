/**
 * The studio flow design review (2026-12-15): people the shots name who are not in the cast (M1), a render you left
 * on the Projects list and on the other step (M2), the run bar in the steps' words with what a paused run will make
 * (M3), and the tile whose "Make at full size" sat on its name (m1). Drawn to markup; translations are the defaults.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardGuide, StoryboardProject } from "../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    i18n: { language: "en" },
    t: (key: string, options: Record<string, unknown> = {}) =>
      String(options.defaultValue ?? key)
        .replace(/\{(\w+), plural, (?:=0 \{[^}]*\} )?one \{([^}]*)\} other \{([^}]*)\}\}/g, (_m, name: string, one: string, other: string) => (options[name] === 1 ? one : other).replace("#", String(options[name])))
        .replace(/\{(\w+)\}/g, (match, name: string) => (name in options ? String(options[name]) : match)),
  }),
}));
const effects = vi.hoisted(() => ({ info: null as unknown }));
vi.mock("../timeline/timelineApi", async (original) => ({
  ...(await original<object>()),
  getEffectsInfo: vi.fn(async () => effects.info),
}));

import { mountHook } from "../../__tests__/hookRunner";
import { FilmAdviceContext } from "../../FilmModelAdvice";
import { PausedBatchBar } from "../../PausedBatchBar";
import { ModelSelect } from "../../ProjectDefaultsPanel";
import { renderText } from "../../ProjectCard";
import { cardStatus, renderOf } from "../../useStoryboardProjects";
import type { UseStoryboardResult } from "../../useStoryboard";
import { batch, shot, take } from "../../variations/__tests__/fixtures";
import { defaultPictureCount, makingSlots } from "../pictures/makingLogic";
import { RunKeepsBatchProvider } from "../../lead/LeadHold";
import { FlowTile, MakingTile, RunStrip } from "../pictures/parts";
import { FilmSoFar } from "../overview/FilmSoFar";
import { ShotRow } from "../shots/ShotRow";
import { nameList, uncastNames, uncastShotIds } from "../shots/uncastLogic";
import { EffectsCard } from "../timeline/EffectsCard";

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

  it("leaves out clause-start capitals, common nouns and sky bodies (B1578)", () => {
    const song = film({
      brief: "A music video for a song about a city at night.",
      shots: [
        { stillPrompt: "Lanterns sway in the dark, Red paper glowing. Steam rises from a red lantern." },
        { stillPrompt: "Wet streets, Red paper torn, Steam from a grate, the rain falls." },
        { stillPrompt: "A street at night, Rain on glass, a blue light of Police cars." },
        { stillPrompt: "The window glows, Rain streaks, flashing Police lights, Paper in the gutter, wet paper." },
        { stillPrompt: "A sky over Saturn and the Moon, the curve of Earth below." },
        { stillPrompt: "Rings of Saturn, a pale Moon, the blue Earth turning." },
      ],
    });
    expect(uncastNames(song)).toEqual([]);
  });

  // SF-12. Prompts as pairs: what we see, what moves; none ends in a full stop, as people type them.
  const typed = (brief: string, ...shots: [string, string][]) => film({ name: "X", brief, shots: shots.map(([stillPrompt, motionPrompt]) => ({ stillPrompt, motionPrompt })) });

  it("takes the first word of the next text for no name when the one before has no full stop", () => {
    expect(uncastNames(typed("Morning in a harbour.",
      ["A quiet pier at dawn", "Waves roll in"], ["Boats at the quay", "Waves hit the wall"], ["Gulls over the mast", "Boats drift, Waves break"]))).toEqual([]);
  });

  it("takes no noun of a German film for a person", () => {
    expect(uncastNames(typed("Eine Bäckerin backt Brot in der Stadt.",
      ["Die Bäckerin formt das Brot im Licht der Lampe", "Mehl fällt auf den Tisch"], ["Eine alte Stadt im Regen, das Brot im Korb", "Die Bäckerin geht über die Brücke"]))).toEqual([]);
  });

  it("still finds a missing person: in English, in French, and in a German film whose shots the writer wrote in English", () => {
    expect(uncastNames(typed("At dawn Ada feeds the gulls.",
      ["On the pier Ada feeds the gulls", "Waves roll in"], ["Boats rock in the harbour", "Boats turn"], ["In the wind Ada waves", "Boats drift"]))).toEqual([{ name: "Ada", shotIds: ["s1", "s3"] }]);
    expect(uncastNames(typed("Chaque matin, Colette ouvre la boulangerie de la rue.",
      ["Dans la rue, on voit Colette sous la pluie", "Elle marche"], ["Le four éclaire Colette", "La porte s'ouvre"]))).toEqual([{ name: "Colette", shotIds: ["s1", "s2"] }]);
    expect(uncastNames(typed("Die Bäckerin Anna backt Brot in der Stadt.",
      ["At dawn Anna kneads the dough", "She looks up"], ["In the street Anna carries bread", "Rain falls"]))).toEqual([{ name: "Anna", shotIds: ["s1", "s2"] }]);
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

  it("shows the run in full on Export, where Make at full size starts it, with Pause and Stop", () => {
    const running = batch("clip", [{ kind: "clip", state: "running", shotId: "s1" }], { state: "running" });
    const html = renderToStaticMarkup(<RunStrip story={{ ...story(running), pauseBatch: vi.fn() } as unknown as UseStoryboardResult} hold={null} />);
    expect(html).toContain("Making clips");
    expect(html).toContain(">Pause</button>");
    expect(html).toContain(">Stop the rest</button>");
    expect(html).not.toContain("flow-run-link");
  });

  it("says a paused run in one line with no buttons while Do the rest holds the project: that run carries it on (ST-3)", () => {
    const html = renderToStaticMarkup(<RunStrip story={story()} hold="A run is on." step="clips" onTab={vi.fn()} />);
    expect(html).toContain("Clips paused: 2 to make");
    expect(html).not.toContain("<button");
  });

  it("says it in one line with no buttons while the stopped run's card carries it on (ST-24)", () => {
    const html = renderToStaticMarkup(<RunKeepsBatchProvider value><RunStrip story={story()} hold={null} step="clips" onTab={vi.fn()} /></RunKeepsBatchProvider>);
    expect(html).toContain("Clips paused: 2 to make");
    expect(html).not.toContain("<button");
    const live = batch("clip", [{ kind: "clip", state: "running", shotId: "s1" }], { state: "running" });
    const ending = renderToStaticMarkup(<RunKeepsBatchProvider value><RunStrip story={story(live)} hold={null} step="clips" onTab={vi.fn()} /></RunKeepsBatchProvider>);
    expect(ending).toContain("Making clips");
    expect(ending).not.toContain("<button");
  });

  it("offers to clear a paused run whose shots lost their files, never to resume it, also beside a run's card (ST-7)", () => {
    const shots = (s2: string, s3: string) => [{ id: "s1", takes: [], status: "ready" }, { id: "s2", takes: [], status: s2 }, { id: "s3", takes: [], status: s3 }];
    const strip = (s2: string, s3: string, kept = false) => renderToStaticMarkup(
      <RunKeepsBatchProvider value={kept}>
        <RunStrip story={{ ...story(), project: { shots: shots(s2, s3) } } as unknown as UseStoryboardResult} hold={null} step="clips" onTab={vi.fn()} />
      </RunKeepsBatchProvider>);
    for (const html of [strip("missing", "missing"), strip("missing", "missing", true)]) {
      expect(html).toContain("The files of its shots cannot be found, so it cannot go on.");
      expect(html).toContain(">Clear</button>");
      expect(html).not.toMatch(/>Resume<|>Stop the rest</);
    }
    expect(strip("missing", "ready")).toContain(">Resume</button>"); // one of its shots can still be made
    expect(strip("missing", "ready")).not.toContain(">Clear</button>");
  });

  it("keeps the full bar on the other step while a run of that step waits behind it, with its Cancel", () => {
    const running = batch("still", [{ kind: "still", state: "running", shotId: "s1" }], { state: "running" });
    const waiting = batch("more-clips", [{ kind: "clip", state: "queued", shotId: "s1" }], { id: "b2", state: "queued" });
    const s = { batch: running, batchProgress: null, busy: false, cancelBatch: vi.fn(), waitingRuns: [waiting], waitingBatches: 1, cancelWaiting: vi.fn() } as unknown as UseStoryboardResult;
    const html = renderToStaticMarkup(<RunStrip story={s} hold={null} step="clips" onTab={vi.fn()} />);
    expect(html).toContain("1 more run waiting");
    expect(html).not.toContain("flow-run-link");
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

describe("smaller fixes (review m2, m4, m6, m7)", () => {
  it("Effects with no sound model: one sentence and the way to Music and Audio > Models, as on the Music card", async () => {
    effects.info = {
      choice: null, models: [], seconds: 4, model: null, estimate: null,
      needed: { id: "sa3", name: "Stable Audio 3 Small SFX", installed: false },
      reason: "The sounds pack is not installed. Install it from Music > Models.",
    };
    const open = vi.fn();
    const mounted = mountHook(() => EffectsCard({ projectId: "p", revision: 1, playheadS: 0, heldBy: null, disabled: false, onChooseModel: vi.fn(), onChanged: vi.fn(), onOpenModels: open }));
    await new Promise((r) => setTimeout(r, 0));
    const html = renderToStaticMarkup(mounted.now);
    expect(html).toContain("No sound model is installed yet. Get Stable Audio 3 Small SFX under Music and Audio &gt; Models.");
    expect(html).not.toContain("The sounds pack is not installed");
    expect(html).toContain(">Open Music and Audio Models</button>");
  });

  it("a chosen model that is not installed shows its catalogue name, not its repo id", () => {
    const html = renderToStaticMarkup(
      <FilmAdviceContext.Provider value={{ image: [], video: [{ id: "dgrauet/ltx-2.5-mlx-q4", name: "LTX-2.5" }] }}>
        <ModelSelect label="Clips" value="dgrauet/ltx-2.5-mlx-q4" choices={[]} disabled={false} onChange={vi.fn()} />
      </FilmAdviceContext.Provider>,
    );
    expect(html).toContain(">LTX-2.5 (not installed)</option>");
    expect(html).not.toContain(">dgrauet/ltx-2.5-mlx-q4<");
  });

  it("The film so far counts the characters only, not the style and the places", () => {
    const p = {
      id: "p", revision: 1, shots: [shot([], { id: "s1" })], audio: [], batches: [], defaults: { exportPreset: "16:9", width: 1280, height: 720 },
      references: {
        characters: [{ id: "m", name: "Mara", description: "", images: [] }, { id: "t", name: "Theo", description: "", images: [] }],
        places: [{ id: "h", name: "Harbour", description: "", images: [] }],
        styles: [{ id: "st", name: "", description: "warm film", images: [] }],
      },
    } as unknown as StoryboardProject;
    const story = { batch: null, batchProgress: null, busy: false, op: vi.fn() } as unknown as UseStoryboardResult;
    const html = renderToStaticMarkup(<FilmSoFar story={story} project={p} timeline={{ shots: [], audio: [], total: 4, problems: [] } as never} onOpenShot={vi.fn()} />);
    expect(html).toContain("2 in the cast");
  });

  it("a shot's cast chips: a tick for in, a dashed chip for out, the initial when there is no picture", () => {
    const p = {
      id: "p", revision: 1, defaults: { width: 1280, height: 720 }, batches: [],
      references: { characters: [{ id: "m", name: "Mara", description: "", images: [] }, { id: "k", name: "skipper", description: "", images: [] }], places: [], styles: [] },
      shots: [shot([], { id: "s1", referenceImages: ["m"] })],
    } as unknown as StoryboardProject;
    const story = { busy: false, op: vi.fn() } as unknown as UseStoryboardResult;
    const html = renderToStaticMarkup(<ShotRow story={story} project={p} shot={p.shots[0]} number={1} cap={10} canAsk={false} hold={null} onModelMissing={vi.fn()} />);
    expect(html).toMatch(/aria-pressed="true"[^>]*>(?:(?!<\/button>).)*>M<\/span>Mara<svg[^>]*class="flow-cast-toggle__tick"/);
    expect(html).toMatch(/aria-pressed="false"[^>]*>(?:(?!<\/button>).)*>S<\/span>skipper<\/button>/);
  });
});
