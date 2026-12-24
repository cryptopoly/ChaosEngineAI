import i18next from "i18next";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type {
  StoryboardBatchRecord,
  StoryboardGuide,
  StoryboardProject,
  StoryboardShot,
  StoryboardStage,
  StoryboardStageId,
  StoryboardStageStatus,
  StoryboardTimeline,
} from "../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
let estimateNow: unknown = null;
let estimateArgs: unknown[] = [];
vi.mock("../../useProjectEstimate", () => ({
  useProjectEstimate: (...args: unknown[]) => {
    estimateArgs = args;
    return estimateNow;
  },
}));

import type { ProjectTabId } from "../../projectRoute";
import { navItems, selectedNavItem, STAGE_TAB } from "../navLogic";
import { railStages, shownStage } from "../stageLogic";
import { StagePanel } from "../StagePanel";
import { StageRail } from "../StageRail";

function stage(id: StoryboardStageId, status: StoryboardStageStatus, extra: Partial<StoryboardStage> = {}): StoryboardStage {
  return { id, applies: true, optional: false, status, message: `The ${id} sentence.`, action: null, ...extra };
}

function guideWith(current: StoryboardStageId | null, overrides: Partial<Record<StoryboardStageId, Partial<StoryboardStage>>> = {}): StoryboardGuide {
  const stages = [
    stage("overview", "done", { short: { code: "done" } }),
    stage("song", "not-started", { applies: false, optional: true, action: "attach-song", message: "Add the song this film is cut to." }),
    stage("style", "not-started", { optional: true, action: "open-style" }),
    stage("cast", "not-started", { optional: true, action: "open-cast" }),
    stage("shots", "not-started", { action: "plan-shots", message: "Write the shots." }),
    stage("pictures", "not-started", { message: "Write the shots first." }),
    stage("clips", "not-started", { action: "make-final" }),
    stage("lipsync", "not-started", { applies: false, optional: true }),
    stage("timeline", "not-started", { optional: true, action: "open-mixer" }),
    stage("export", "not-started", { action: "open-check" }),
  ].map((s) => ({ ...s, ...(overrides[s.id] ?? {}) }));
  return {
    stages: { current, stages },
    quality: { staleShots: [], draftShots: [] },
    coverage: null,
    failures: [],
    readiness: { ready: true, stops: [], worthFixing: [], forInfo: [] },
    cast: {},
  } as unknown as StoryboardGuide;
}

function shot(id: string): StoryboardShot {
  return {
    id, order: 0, title: "", status: "idle", stillPrompt: "p", motionPrompt: "", referenceImages: [],
    startFrom: "generate", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null,
    speed: 1, takes: [], activeTake: null, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
  };
}

const project = { id: "p1", revision: 2, shots: [shot("a"), shot("b")] } as unknown as StoryboardProject;

/** The navigation row and the panel under it, as the shell puts them together (`initialStage`: the stage picked). */
function render(guide: StoryboardGuide, extra: { musicVideo?: boolean; batch?: StoryboardBatchRecord | null; busy?: boolean; initialStage?: StoryboardStageId; currentTab?: ProjectTabId } = {}) {
  const story = { busy: extra.busy ?? false, batch: extra.batch ?? null, startBatch: vi.fn(), resumeBatch: vi.fn() };
  const rail = railStages(guide.stages, { musicVideo: extra.musicVideo });
  const picked = extra.initialStage ?? null;
  const shown = shownStage(rail, picked);
  const items = navItems(rail);
  const tab = shown ? STAGE_TAB[shown.stage.id] : "overview";
  const selected = selectedNavItem(items, tab, picked ?? shown?.stage.id ?? null);
  return renderToStaticMarkup(
    <>
      <StageRail items={items} selected={selected} onSelect={vi.fn()} />
      {shown ? <StagePanel shown={shown} guide={guide} project={project} story={story} onTab={vi.fn()} currentTab={extra.currentTab} /> : null}
    </>,
  );
}

/** The step buttons on the bar (the Board and the Editor are views, not steps). */
function stageCount(html: string): number {
  return html.match(/id="project-nav-stage-/g)?.length ?? 0;
}

/** The panel under the rail: its sentence and its one button. */
function panel(html: string): string {
  return html.slice(html.indexOf("stage-rail__panel"));
}

/** The name of the stage marked current. */
function currentName(html: string): string | null {
  const item = html.split("<button").find((part) => part.includes('aria-current="step"'));
  return item?.match(/stage-rail__name">([^<]+)</)?.[1] ?? null;
}

/** How the named stage reads (its `stage-rail__step--` class). */
function lookOf(html: string, name: string): string | null {
  const item = html.split("<button").find((part) => part.includes(`stage-rail__name">${name}<`));
  return item?.match(/stage-rail__step--(\w+)/)?.[1] ?? null;
}

describe("a tab's name and its badge are read apart (SF-21)", () => {
  const apart = (html: string) => html.replace(/<span class="sr-only">(, )<\/span>/g, "$1").replace(/<[^>]+>/g, "");

  it("on Clips as a step, and on Cast and Clips as plain tabs", () => {
    const bar = (rail: ReturnType<typeof railStages> | null) =>
      apart(renderToStaticMarkup(<StageRail items={navItems(rail)} selected={null} onSelect={vi.fn()} castCount={2} staleCount={1} />));
    expect(bar(railStages(guideWith("clips").stages, {}))).toContain("Clips, 1 stale");
    expect(bar(null)).toContain("Cast, 2");
    expect(bar(null)).toContain("Clips, 1 stale");
  });
});

describe("step bar for a film without a song", () => {
  it("lists eight steps, Song and Lip sync hidden, with the current one marked", () => {
    const html = render(guideWith("shots"));
    expect(stageCount(html)).toBe(8);
    expect(html).not.toContain(">Song<");
    expect(html).not.toContain(">Lip sync<");
    expect(currentName(html)).toBe("Shots");
    expect(panel(html)).toContain("Write the shots.");
    expect(panel(html)).toMatch(/class="primary-button stage-rail__button">Suggest shots</);
    expect(panel(html).match(/<button/g)).toHaveLength(1);
  });
});

describe("the step's sentence", () => {
  it("is in the person's language with its numbers, on the bar and in the line under it; a key the page does not know stays English", async () => {
    const say = { key: "pictures.left", n: 2 };
    const message = "Make a picture for 2 shots and pick one for each.";
    const known = guideWith("pictures", { pictures: { action: "make-pictures", message, say } });
    const unknown = guideWith("pictures", { pictures: { action: "make-pictures", message, say: { key: "pictures.newer", n: 2 } } });
    i18next.addResourceBundle("xx", "studio", { filmSteps: { line: { pictures: { left: "Bilder: {n, plural, one {#} other {# fehlen}}" } } } }, true, true);
    await i18next.changeLanguage("xx");
    const [translated, english] = [render(known), render(unknown)];
    await i18next.changeLanguage("en");
    expect(translated).toContain('title="Bilder: 2 fehlen"');
    expect(panel(translated)).toContain("Bilder: 2 fehlen");
    expect(translated).not.toContain(message);
    expect(panel(english)).toContain(message);
  });
});

describe("the Style and Cast steps", () => {
  it("come after Overview; Cast's name carries no count (its short line has it, review m18); the Board and the Editor come last, set apart", () => {
    const rail = railStages(guideWith("shots").stages);
    const items = navItems(rail);
    const html = renderToStaticMarkup(<StageRail items={items} selected={null} onSelect={vi.fn()} castCount={3} />);
    expect(html).toMatch(/id="project-nav-stage-cast".*?stage-rail__name">Cast<\/span>/);
    expect(html.match(/project-shell__count/g)).toBeNull();
    expect([...html.matchAll(/id="project-nav-([\w-]+)"/g)].map((m) => m[1])).toEqual([
      "stage-overview", "stage-style", "stage-cast", "stage-shots", "stage-pictures", "stage-clips", "stage-timeline", "stage-export", "freestyle", "editor",
    ]);
    expect(html.match(/stage-rail__step--first-view/g)).toHaveLength(1);
  });

  it("says To do on Export, not N to fix, until the clips are made (review m18)", () => {
    const look = (status: StoryboardStageStatus) => {
      const guide = guideWith("shots", { export: { status, short: { code: "stops", n: 1 } } });
      const html = renderToStaticMarkup(<StageRail items={navItems(railStages(guide.stages))} selected={null} onSelect={vi.fn()} />);
      return html.match(/id="project-nav-stage-export".*?stage-rail__look">([^<]*)</)?.[1];
    };
    expect(look("not-started")).toBe("To do");
    expect(look("needs-attention")).toBe("1 to fix");
  });

  it("reads each step's short status line from the backend", () => {
    const guide = guideWith("pictures", {
      style: { status: "done", short: { code: "picked" } },
      cast: { status: "in-progress", short: { code: "picked", n: 1, total: 3 } },
      shots: { status: "done", short: { code: "shots", n: 8, seconds: 60 } },
      pictures: { status: "in-progress", short: { code: "count", n: 3, total: 8 } },
      timeline: { short: { code: "no-music-yet" } },
      export: { short: { code: "todo" } },
    });
    const html = renderToStaticMarkup(<StageRail items={navItems(railStages(guide.stages))} selected={null} onSelect={vi.fn()} />);
    const line = (id: string) => html.split("<button").find((part) => part.includes(`project-nav-stage-${id}"`))?.match(/stage-rail__look">([^<]+)</)?.[1];
    expect(line("overview")).toBe("Done");
    expect(line("style")).toBe("Picked");
    expect(line("cast")).toBe("1 picked");
    expect(line("shots")).toBe("8 shots, 60 s");
    expect(line("pictures")).toBe("3 of 8");
    expect(line("timeline")).toBe("No music yet");
    expect(line("export")).toBe("To do");
  });

  it("says how many shots an export left out, and one phrase for shots with no words (review m7, m10)", () => {
    const guide = guideWith("clips", {
      shots: { status: "needs-attention", short: { code: "blank", n: 2 } },
      export: { status: "needs-attention", short: { code: "exported-part", n: 3 } },
    });
    const html = renderToStaticMarkup(<StageRail items={navItems(railStages(guide.stages))} selected={null} onSelect={vi.fn()} />);
    const line = (id: string) => html.split("<button").find((part) => part.includes(`project-nav-stage-${id}"`))?.match(/stage-rail__look">([^<]+)</)?.[1];
    expect(line("shots")).toBe("2 with no words");
    expect(line("export")).toBe("Exported, 3 left out");
  });

  it("shows the step in view by its number, not a tick", () => {
    const rail = railStages(guideWith("pictures", { shots: { status: "done" } }).stages);
    const items = navItems(rail);
    const html = renderToStaticMarkup(<StageRail items={items} selected={items[3] ?? null} onSelect={vi.fn()} />);
    const shots = html.split("<button").find((part) => part.includes('project-nav-stage-shots"')) ?? "";
    expect(shots).toContain("is-shown");
    expect(shots).toMatch(/stage-rail__mark" aria-hidden="true">4</);
  });

  it("shows no count for an empty cast", () => {
    const items = navItems(railStages(guideWith("shots").stages));
    expect(renderToStaticMarkup(<StageRail items={items} selected={null} onSelect={vi.fn()} />)).not.toContain("project-shell__count");
  });
});

describe("stage rail in each status", () => {
  it("not started: the sentence and its button", () => {
    const html = render(guideWith("clips", { shots: { status: "done" }, pictures: { status: "done" }, clips: { message: "Make the shots at 1280 x 720." } }));
    expect(html).toContain("stage-rail__step--current");
    expect(panel(html)).toContain("Make the shots at 1280 x 720.");
    expect(panel(html)).toContain(">Make them full size<");
  });

  it("in progress: a running batch offers Watch the progress", () => {
    const running = { id: "b1", state: "running", results: [] } as unknown as StoryboardBatchRecord;
    const html = render(guideWith("pictures", { shots: { status: "done" }, pictures: { status: "in-progress", action: "watch-batch", message: "The shots are being made." } }), { batch: running });
    expect(panel(html)).toContain("The shots are being made.");
    expect(panel(html)).toMatch(/<button[^>]*>Watch the progress</);
    expect(panel(html)).not.toContain("disabled");
  });

  it("in progress while paused: Resume", () => {
    const paused = { id: "b1", state: "paused", results: [] } as unknown as StoryboardBatchRecord;
    const html = render(guideWith("pictures", { pictures: { status: "in-progress", action: "resume-batch" } }), { batch: paused });
    expect(panel(html)).toMatch(/<button[^>]*>Resume</);
    expect(panel(html)).not.toContain("disabled");
  });

  it("needs attention: marked on the rail, with its fix", () => {
    const html = render(guideWith("pictures", { pictures: { status: "needs-attention", action: "retry-failed", message: "2 shots did not render." } }), { initialStage: "pictures" });
    expect(panel(html)).toContain("stage-rail__panel--attention");
    expect(currentName(html)).toBe("Pictures");
    expect(panel(html)).toContain("2 shots did not render.");
    expect(panel(html)).toContain(">Try them again<");
    const elsewhere = render(guideWith("clips", { pictures: { status: "needs-attention", action: "retry-failed" } }));
    expect(elsewhere).toContain("stage-rail__step--attention");
    expect(elsewhere).toContain("Needs a look");
  });

  it("done: a tick, and no button when the stage has nothing to press", () => {
    const html = render(guideWith("clips", { shots: { status: "done", action: null, message: "The shots are written." } }), { initialStage: "shots" });
    expect(html).toContain("stage-rail__step--done");
    expect(panel(html)).toContain("The shots are written.");
    expect(panel(html)).not.toContain("<button");
  });

  it("skipped: an optional stage the work moved past", () => {
    const html = render(guideWith("clips", { shots: { status: "done" }, pictures: { status: "done" } }));
    expect(lookOf(html, "Cast")).toBe("skipped");
    expect(html).toContain("Optional");
  });

  it("waits with a batch button while a change is saving or another batch runs", () => {
    estimateNow = null;
    const drafts = guideWith("pictures", { pictures: { action: "make-drafts", message: "Make quick drafts to choose the shots you like." } });
    expect(panel(render(drafts))).not.toContain("disabled");
    expect(panel(render(drafts, { busy: true }))).toContain("disabled");
    const running = { id: "b1", state: "running", results: [] } as unknown as StoryboardBatchRecord;
    expect(panel(render(drafts, { batch: running }))).toContain("disabled");
    // Opening a tab never waits.
    expect(panel(render(guideWith("shots"), { busy: true }))).not.toContain("disabled");
  });

  it("leaves out a button that would only open the tab already open (B1400)", () => {
    const exporting = guideWith("export", { export: { action: "export" } });
    expect(panel(render(exporting))).toContain(">Open Export<");
    const onExport = panel(render(exporting, { currentTab: "export" }));
    expect(onExport).toContain("The export sentence.");
    expect(onExport).not.toContain("<button");
    // A batch still starts from its own step, and a Song action still scrolls to the Song section on Shots.
    expect(panel(render(guideWith("clips"), { currentTab: "clips" }))).toContain(">Make them full size<");
    expect(panel(render(guideWith("shots"), { musicVideo: true, currentTab: "shots" }))).toContain(">Add the song<");
  });

  it("keeps Make off and says why when no model is installed (FU-474)", () => {
    estimateNow = { missing: ["No image model is installed."] };
    const html = render(guideWith("pictures", { pictures: { action: "make-drafts" } }));
    expect(panel(html)).toContain("No image model is installed.");
    expect(panel(html)).toContain("disabled");
    estimateNow = null;
  });
});

describe("the step line's Make on its own step (review m1, m14)", () => {
  it("prices Make the pictures as a picture batch, so a missing clip model is not named", () => {
    render(guideWith("pictures", { pictures: { action: "make-pictures" } }), { currentTab: "overview" });
    expect(estimateArgs[4]).toBe("still");
    expect(estimateArgs[5]).toBe(false);
  });

  it("leaves Make the pictures out on Pictures, where the step's own card has it, and keeps it elsewhere", () => {
    const pictures = guideWith("pictures", { pictures: { action: "make-pictures" } });
    expect(panel(render(pictures, { currentTab: "pictures" }))).not.toContain(">Make the pictures<");
    expect(panel(render(pictures, { currentTab: "pictures" }))).toContain("Write the shots first.");
    expect(panel(render(pictures, { currentTab: "overview" }))).toContain(">Make the pictures<");
    // On Clips too (review M4): the card has the step's one Make; elsewhere the step line keeps it.
    const clips = guideWith("clips", { clips: { action: "make-clips" } });
    expect(panel(render(clips, { currentTab: "clips" }))).not.toContain(">Make the clips<");
    expect(panel(render(clips, { currentTab: "overview" }))).toContain(">Make the clips<");
  });
});

describe("the stage's sentence with no shot yet", () => {
  const empty = { id: "p2", revision: 1, shots: [] } as unknown as StoryboardProject;
  const story = { busy: false, batch: null, startBatch: vi.fn(), resumeBatch: vi.fn() };
  function drafts(extra: { currentTab?: ProjectTabId; project?: StoryboardProject }) {
    const guide = guideWith("shots");
    const shown = shownStage(railStages(guide.stages), "pictures")!;
    return renderToStaticMarkup(
      <StagePanel shown={shown} guide={guide} project={extra.project ?? empty} story={story} onTab={vi.fn()} currentTab={extra.currentTab ?? "pictures"} />,
    );
  }

  it("with no shot yet, on the tab where a shot is added, it says to add one instead of sending the owner away", () => {
    const html = drafts({});
    expect(html).toContain("<strong>Pictures</strong> · Add your first shot.");
    expect(html).not.toContain("Write the shots first.");
  });

  it("keeps the stage's own sentence on another tab, and once a shot exists", () => {
    expect(drafts({ currentTab: "overview" })).toContain("Write the shots first.");
    expect(drafts({ project })).toContain("Write the shots first.");
  });
});

describe("the step line", () => {
  it("says which step of how many, with Back and Next", () => {
    const guide = guideWith("shots");
    const shown = shownStage(railStages(guide.stages), "shots")!;
    const story = { busy: false, batch: null, startBatch: vi.fn(), resumeBatch: vi.fn() };
    const html = renderToStaticMarkup(
      <StagePanel shown={shown} guide={guide} project={project} story={story} onTab={vi.fn()} currentTab="shots"
        position={{ number: 4, count: 8 }} prev={{ label: "Cast", onClick: vi.fn() }} next={{ label: "Pictures", onClick: vi.fn() }} />,
    );
    expect(html).toContain("Step 4 of 8");
    expect(html).toContain(">Back: Cast<");
    expect(html).toContain(">Next: Pictures<");
  });

  it("on the Board or the Editor names the current step and opens it, with no Back, Next or step button (review m19)", () => {
    const guide = guideWith("cast", { cast: { action: "open-cast" } });
    const shown = shownStage(railStages(guide.stages), null)!;
    const story = { busy: false, batch: null, startBatch: vi.fn(), resumeBatch: vi.fn() };
    const open = vi.fn();
    const html = renderToStaticMarkup(
      <StagePanel shown={shown} guide={guide} project={project} story={story} onTab={vi.fn()} currentTab="freestyle" view={{ label: "Cast", onClick: open }} />,
    );
    expect(html).toContain("Current step");
    expect(html).toContain(">Open Cast<");
    expect(html).not.toContain("Step ");
    expect(html).not.toContain("Back:");
    expect(html).not.toContain("Next:");
    expect(html.match(/<button/g)).toHaveLength(1);
  });

  it("on Export counts the check's own list, not the backend's alone (review m9)", () => {
    const guide = guideWith("export", {
      export: { status: "not-started", action: "open-check", message: "1 point is worth a look before you export.", short: { code: "todo" } },
      style: { short: { code: "todo" } },
      timeline: { short: { code: "no-music-yet" } },
    });
    (guide as unknown as { quality: unknown }).quality = { staleShots: [], draftShots: [], target: { width: 1280, height: 720 }, draftSize: { width: 640, height: 384 }, takes: {} };
    const film = { ...project, name: "Film", plan: { brief: "", filmSeconds: 8 }, song: null, references: { characters: [], places: [], styles: [] }, export: { endCard: false } } as unknown as StoryboardProject;
    const timeline = { total: 8, shots: [{ id: "a", ready: true }, { id: "b", ready: true }] } as unknown as StoryboardTimeline;
    const shown = shownStage(railStages(guide.stages), "export")!;
    const story = { busy: false, batch: null, startBatch: vi.fn(), resumeBatch: vi.fn() };
    const html = renderToStaticMarkup(<StagePanel shown={shown} guide={guide} project={film} timeline={timeline} story={story} onTab={vi.fn()} currentTab="export" />);
    // The style not picked and the music not made: two lines of the check are worth a look.
    expect(html).toContain("2 points are worth a look before you export.");
    expect(html).not.toContain("1 point is worth a look");

    // Once the film is written, the backend's own line stands (the check's points no longer lead).
    const done = guideWith("export", { export: { status: "done", action: null, message: "The film is exported.", short: { code: "todo" } } });
    (done as unknown as { quality: unknown }).quality = (guide as unknown as { quality: unknown }).quality;
    const after = renderToStaticMarkup(
      <StagePanel shown={shownStage(railStages(done.stages), "export")!} guide={done} project={film} timeline={timeline} story={story} onTab={vi.fn()} currentTab="export" />,
    );
    expect(after).toContain("The film is exported.");
    expect(after).not.toContain("worth a look");
  });
});

describe("step bar for a music video", () => {
  it("shows the Song stage first and leads with it before a song is attached", () => {
    const html = render(guideWith("shots"), { musicVideo: true });
    expect(stageCount(html)).toBe(10);
    expect(currentName(html)).toBe("Song");
    expect(panel(html)).toContain("Add the song this film is cut to.");
    expect(panel(html)).toContain(">Add the song<");
  });

  it("moves on once the song is attached", () => {
    const html = render(guideWith("shots", { song: { applies: true, status: "done", action: null }, lipsync: { applies: true } }), { musicVideo: true });
    expect(currentName(html)).toBe("Shots");
  });
});

describe("one bright button a step, and a render you left (design review M2, M4)", () => {
  const story = { busy: false, batch: null, startBatch: vi.fn(), resumeBatch: vi.fn() };
  function line(guide: StoryboardGuide, id: StoryboardStageId, extra: { currentTab?: ProjectTabId; view?: boolean; cardActs?: boolean } = {}) {
    const shown = shownStage(railStages(guide.stages), id)!;
    return renderToStaticMarkup(
      <StagePanel shown={shown} guide={guide} project={project} story={story} onTab={vi.fn()} currentTab={extra.currentTab}
        prev={{ label: "Back", onClick: vi.fn() }} next={{ label: "On", onClick: vi.fn() }}
        view={extra.view ? { label: "Clips", onClick: vi.fn() } : null} cardActs={extra.cardActs} />,
    );
  }

  it("has no bright button while the run's card has one (ST-24)", () => {
    const done = guideWith(null, { shots: { status: "done", action: null } });
    expect(line(done, "shots", { currentTab: "shots", cardActs: true })).toMatch(/class="secondary-button stage-rail__next"[^>]*>Next: On</);
    const todo = line(guideWith("shots"), "shots", { currentTab: "overview", cardActs: true });
    expect(todo).toMatch(/class="secondary-button stage-rail__button"[^>]*>Suggest shots</);
    expect(todo).not.toContain("primary-button");
  });

  it("makes Next the bright button once the step is done, and a quiet one before", () => {
    const done = line(guideWith(null, { shots: { status: "done", action: null } }), "shots", { currentTab: "shots" });
    expect(done).toMatch(/class="primary-button stage-rail__next"[^>]*>Next: On</);
    expect(done).toMatch(/class="secondary-button stage-rail__back"/);
    const todo = line(guideWith("shots"), "shots", { currentTab: "overview" });
    expect(todo).toMatch(/class="secondary-button stage-rail__next"/);
    expect((todo.match(/primary-button/g) ?? []).length).toBe(1); // the step's own Suggest shots
    expect(todo).toMatch(/class="primary-button stage-rail__button"[^>]*>Suggest shots</);
  });

  it("leaves Resume to the run's own bar on its step, and keeps it elsewhere", () => {
    const guide = guideWith("clips", { clips: { status: "in-progress", action: "resume-batch", short: { code: "paused", n: 2, total: 5 } } });
    expect(line(guide, "clips", { currentTab: "clips" })).not.toContain(">Resume<");
    expect(line(guide, "clips", { currentTab: "overview" })).toContain(">Resume<");
  });

  it("on a view, Open the current step is a quiet button: the view keeps its own bright one", () => {
    expect(line(guideWith("clips"), "clips", { view: true })).toMatch(/class="secondary-button stage-rail__button stage-rail__open"/);
  });

  it("marks the step with a render being made or paused, and says so on the bar", () => {
    const paused = render(guideWith("clips", { clips: { status: "in-progress", short: { code: "paused", n: 2, total: 5 } } }));
    expect(paused).toContain('class="stage-rail__look stage-rail__look--paused">Paused<');
    expect(currentName(paused)).toBe("Clips");
    const making = render(guideWith("pictures", { pictures: { status: "in-progress", short: { code: "making", n: 1, total: 5 } } }));
    expect(making).toContain('class="stage-rail__look stage-rail__look--making">Making<');
  });
});
