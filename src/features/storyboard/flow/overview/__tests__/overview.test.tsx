import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import type { StoryboardEstimate } from "../../../../../api/storyboard";
import type { LeadReady } from "../../../../../api/storyboardLead";
import { SDCPP_INSTALLABLE } from "../../../../../components/models/__tests__/fixtures";
import type { MusicModelVariant, StoryboardProject, StoryboardShot, StoryboardTimeline } from "../../../../../types";
import { FilmAdviceContext, type FilmAdvice } from "../../../FilmModelAdvice";
import { LENGTH_CHOICES } from "../../../planLogic";
import type { UseStoryboardResult } from "../../../useStoryboard";
import { audioChoices, audioModelsOf } from "../audioModels";
import { FilmCard } from "../FilmCard";
import { FilmSoFar } from "../FilmSoFar";
import { ModelsCard } from "../ModelsCard";
import { draftClipSize, lengthText, musicModelReady, musicSecondsFor, otherLength, sumFigures, timeRows, timeTotals } from "../overviewLogic";
import { TimeTable } from "../TimeTable";

const t = (_key: string, options: Record<string, unknown>) =>
  String(options.defaultValue).replace(/\{(\w+)\}/g, (_m, name: string) => String(options[name]));

function shot(id: string): StoryboardShot {
  return {
    id, order: 0, title: `Shot ${id}`, status: "idle", stillPrompt: "a street", motionPrompt: "", referenceImages: [],
    startFrom: "generate", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null,
    speed: 1, takes: [], activeTake: null, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
  } as unknown as StoryboardShot;
}

const project = {
  id: "p1", name: "Fox film", revision: 3, shots: ["a", "b", "c"].map(shot), audio: [], captions: [], batches: [],
  references: { characters: [], places: [], styles: [] },
  plan: { brief: "A fox crosses a frozen lake at dawn.", filmSeconds: 30 },
  defaults: {
    exportPreset: "16:9", aspect: "16:9", resolution: "1080p", width: 1920, height: 1080, fps: 24, imageModel: null,
    finalImageModel: null, videoModel: null, musicModel: null, soundModel: "none", chatModel: null, voice: null,
  },
  export: {},
} as unknown as StoryboardProject;
const timeline = { shots: [], audio: [], total: 12, problems: [] } as unknown as StoryboardTimeline;
const story = { batch: null, batchProgress: null, busy: false, op: vi.fn(), startBatch: vi.fn(), cancelBatch: vi.fn() } as unknown as UseStoryboardResult;
const ready: LeadReady = {
  lines: [], roomGb: 20, lookModels: [], canStart: true,
  resolutions: { "720p": { level: "safe", needGb: 8 }, "1080p": { level: "tight", needGb: 14 }, "2160p": { level: "wontfit", needGb: 40 } },
};

function estimate(over: Partial<StoryboardEstimate>): StoryboardEstimate {
  return {
    what: "clip", shots: 3, stills: 3, clips: 3, seconds: null, peakGb: null, totalGb: null, diskMb: null, basis: "estimated",
    missing: [], imageModel: null, videoModel: null, ...over,
  } as StoryboardEstimate;
}

describe("Overview logic", () => {
  it("offers the eight lengths of the design, and Other for anything else", () => {
    expect([...LENGTH_CHOICES]).toEqual([15, 30, 45, 60, 90, 120, 180, 300]);
    expect(otherLength(45)).toBeNull();
    expect(otherLength(null)).toBeNull();
    expect(otherLength(75)).toBe(75);
    expect(lengthText(t, 15)).toBe("15 s");
    expect(lengthText(t, 90)).toBe("1 min 30 s");
    expect(lengthText(t, 300)).toBe("5 min");
  });

  it("marks a line Measured only when it was timed on this computer", () => {
    const rows = timeRows({
      shots: 3, seconds: 12, musicSeconds: 22, music: { seconds: 40 },
      pictures: estimate({ what: "still", stillSeconds: 60, basis: "measured" }),
      draftClips: estimate({ clipSeconds: 120, basis: "measured" }),
      fullClips: estimate({ clipSeconds: 600, basis: "estimated" }),
    });
    expect(rows.map((row) => [row.id, row.figure.seconds, row.figure.measured])).toEqual([
      ["pictures", 60, true], ["draftClips", 120, true], ["fullClips", 600, false], ["music", 40, false],
    ]);
    const totals = timeTotals(rows);
    expect(totals.draft).toEqual({ seconds: 220, measured: false });
    expect(totals.full).toEqual({ seconds: 700, measured: false });
  });

  it("says why a figure is missing, and a film with no music adds nothing", () => {
    const rows = timeRows({
      shots: 0, seconds: 30, musicSeconds: 40, music: "none", pictures: null, draftClips: null, fullClips: null,
    });
    expect(rows[3].figure).toEqual({ seconds: 0, measured: false, why: "none" });
    expect(sumFigures([{ seconds: 10, measured: true }, rows[3].figure])).toEqual({ seconds: 10, measured: true });
    const missing = timeRows({ shots: 2, seconds: 8, musicSeconds: 18, music: null, pictures: estimate({ stillSeconds: null, missing: ["image"] }), draftClips: null, fullClips: null });
    expect(missing[0].figure.why).toBe("no-model");
    expect(timeTotals(missing).draft.seconds).toBeNull();
  });

  it("a total that leaves a line out is the least it takes, and is never Measured (ST-12)", () => {
    const rows = timeRows({
      shots: 3, seconds: 12, musicSeconds: 22, music: { seconds: 40, measured: true },
      pictures: estimate({ what: "still", stillSeconds: 60, basis: "measured" }), draftClips: null, fullClips: estimate({ clipSeconds: 600, basis: "measured" }),
    });
    expect(timeTotals(rows)).toEqual({ draft: { seconds: 100, measured: false, partial: true }, full: { seconds: 700, measured: true } });
    const html = renderToStaticMarkup(<TimeTable rows={rows} draftSize={null} fullSize={{ width: 1920, height: 1080 }} musicModel={null} />);
    expect(html).toMatch(/data-row="total-draft">.*?at least 1 min 40 s/);
    expect(html).toMatch(/data-row="total-full">.*?>11 min 40 s/);
  });

  it("an attached song leaves no music to make", () => {
    const rows = timeRows({ shots: 3, seconds: 12, musicSeconds: 22, music: "song", pictures: estimate({ what: "still", stillSeconds: 60 }), draftClips: estimate({ clipSeconds: 40 }), fullClips: null });
    expect(timeTotals(rows).draft).toEqual({ seconds: 100, measured: false });
    const html = renderToStaticMarkup(<TimeTable rows={rows} draftSize={null} fullSize={{ width: 1920, height: 1080 }} musicModel={null} />);
    expect(html).toContain("The attached song: nothing to make");
    expect(html).not.toContain("Music times come from");
  });
});

describe("What it takes", () => {
  it("before the shots: the times are for the planned ones, and a film with no length waits for one (polish review n16, B1533 m13, ST-20)", () => {
    const size = { draftSize: null, fullSize: { width: 1920, height: 1080 }, musicModel: null };
    const none = timeRows({ shots: 0, seconds: 0, musicSeconds: 0, music: null, pictures: null, draftClips: null, fullClips: null });
    // Nothing is known yet: one sentence instead of a table of lines that each wait (STUDIO-7).
    const html = renderToStaticMarkup(<TimeTable rows={none} noLength {...size} />);
    expect(html).toContain("The times show here once the film has a length.");
    expect(html).not.toContain("<table");
    const waiting = timeRows({ shots: 10, seconds: 50, musicSeconds: 60, music: null, pictures: null, draftClips: null, fullClips: null });
    expect(waiting[0].count).toBe(10);
    expect(renderToStaticMarkup(<TimeTable rows={waiting} loading planned={10} {...size} />)).toContain("Working it out…");
    const priced = timeRows({ shots: 10, seconds: 50, musicSeconds: 60, music: { seconds: 40 }, pictures: estimate({ stills: 10, stillSeconds: 60 }), draftClips: estimate({ clipSeconds: 90 }), fullClips: null });
    const table = renderToStaticMarkup(<TimeTable rows={priced} planned={10} {...size} />);
    expect(table).toContain("the times are for 10 planned shots");
    expect(table).toContain("50 s of draft clips");
  });

  it("shows every line with its time and its Measured or Estimated mark", () => {
    const rows = timeRows({
      shots: 3, seconds: 12, musicSeconds: 22, music: { seconds: 40 },
      pictures: estimate({ what: "still", stillSeconds: 60, basis: "measured" }),
      draftClips: estimate({ clipSeconds: 120, basis: "measured" }),
      fullClips: estimate({ clipSeconds: 600 }),
    });
    const html = renderToStaticMarkup(<TimeTable rows={rows} draftSize={{ width: 960, height: 544 }} fullSize={{ width: 1920, height: 1080 }} musicModel={null} />);
    expect(html).toContain("What it takes");
    expect(html).toContain("3 pictures, one a shot");
    expect(html).toContain("12 s of draft clips, 960 × 544");
    expect(html).toContain("12 s of clips at full size, 1920 × 1080");
    expect(html).toContain("22 s of music, faded out at the end");
    expect(html.match(/>Measured</g)).toHaveLength(2);
    expect(html).toContain(">Estimated<");
    expect(html).toContain("All of it");
    expect(html).not.toContain("come on top");
    const left = renderToStaticMarkup(<TimeTable rows={rows} referencesLeft draftSize={null} fullSize={{ width: 1920, height: 1080 }} musicModel={null} />);
    expect(left).toContain("Style and cast pictures still to make come on top.");
  });
});

describe("the draft clip size (run 2 bug 7)", () => {
  it("is the clip model's own size, not the draft picture size", () => {
    const quality = { draftSize: { width: 640, height: 368 }, draftClipSize: { width: 640, height: 368 } } as never;
    const estimate = { passes: { draft: { width: 640, height: 368, clipWidth: 576, clipHeight: 320 } } } as unknown as StoryboardEstimate;
    expect(draftClipSize(estimate, quality, null)).toEqual({ width: 576, height: 320 });
    // Automatic: only the estimate knows which model that is, so no size is named before it answers.
    expect(draftClipSize(null, quality, null)).toBeNull();
    // A model chosen for the film: the guide knows its size at once, and it stays the same when the estimate answers.
    const chosen = { draftSize: { width: 640, height: 368 }, draftClipSize: { width: 576, height: 320 } } as never;
    const plain = { passes: { draft: { clipWidth: 640, clipHeight: 368 } } } as unknown as StoryboardEstimate; // it cannot run here
    for (const answer of [null, estimate, plain]) expect(draftClipSize(answer, chosen, "ltx")).toEqual({ width: 576, height: 320 });
    expect(draftClipSize(null, { draftSize: { width: 640, height: 368 } } as never, "ltx")).toEqual({ width: 640, height: 368 });
    expect(draftClipSize(estimate, null, "ltx")).toEqual({ width: 576, height: 320 });
    expect(draftClipSize(null, null, "ltx")).toBeNull();
  });
});

describe("Your film", () => {
  it("has the name, the brief, the eight lengths with Other, the sizes with their fit, the shape and the frame rate", () => {
    const html = renderToStaticMarkup(<FilmCard story={story} project={project} ready={ready} onUseSize={vi.fn()} onFormat={vi.fn()} />);
    expect(html).toContain("Your film");
    expect(html).toContain('value="Fox film"');
    expect(html).toContain("A fox crosses a frozen lake at dawn.");
    expect(html).toContain("Tidy it up for me");
    for (const label of ["15 s", "30 s", "45 s", "1 min", "1 min 30 s", "2 min", "3 min", "5 min", "Other"]) expect(html).toContain(`>${label}<`);
    expect(html).toMatch(/aria-pressed="true"[^>]*>30 s</);
    expect(html).toMatch(/data-fit="safe"[^>]*>.*?720p.*?Fits/s);
    expect(html).toMatch(/data-fit="wontfit"[^>]*>.*?4K.*?Will not fit/s);
    // The same five sizes New project offers (review m4).
    expect([...html.matchAll(/class="preset-pill-label">([^<]+)</g)].map((m) => m[1]).slice(0, 5)).toEqual(["480p", "720p", "1080p", "1440p", "4K"]);
    expect(html).toContain("Frame rate");
  });

  it("asks for the film's title where a card would show a description (ST-15)", () => {
    const card = (name: string, titleAsk: unknown, over: Record<string, unknown> = {}) => renderToStaticMarkup(
      <FilmCard story={{ ...story, guide: { titleAsk } } as unknown as UseStoryboardResult} project={{ ...project, name, ...over } as StoryboardProject}
        ready={null} onUseSize={vi.fn()} onFormat={vi.fn()} />,
    );
    expect(card("A 20 second trailer", { cards: ["endCard"], on: false })).toContain("Give the film its title here and it goes on the card.");
    expect(card("A 20 second trailer", { cards: ["endCard"], on: true })).toContain("A title card shows this name. Give the film its title here.");
    // Named from the brief's own words, and on the end card.
    expect(card("A fox crosses a frozen lake", null, { export: { endCard: true } })).toContain("The end card shows this name, taken from your brief.");
    expect(card("A fox crosses a frozen lake", null)).not.toContain("title-ask");
    expect(card("Fox at Dawn", null, { export: { endCard: true } })).not.toContain("title-ask");
  });

  it("shows Other with the length when the film's length is not one of the choices", () => {
    const odd = { ...project, plan: { brief: "", filmSeconds: 75 } } as unknown as StoryboardProject;
    const html = renderToStaticMarkup(<FilmCard story={story} project={odd} ready={null} onUseSize={vi.fn()} onFormat={vi.fn()} />);
    expect(html).toMatch(/aria-pressed="true"[^>]*>Other</);
    expect(html).toContain('value="75"');
  });

  it("offers the song's length when an attached song and the Length disagree", () => {
    const withSong = { ...project, song: { seconds: 64 } } as unknown as StoryboardProject;
    const html = renderToStaticMarkup(<FilmCard story={story} project={withSong} ready={null} onUseSize={vi.fn()} onFormat={vi.fn()} />);
    expect(html).toContain("The song runs 1 min 4 s.");
    expect(html).toContain("Use the song&#x27;s length");
    const same = { ...project, song: { seconds: 30 } } as unknown as StoryboardProject;
    expect(renderToStaticMarkup(<FilmCard story={story} project={same} ready={null} onUseSize={vi.fn()} onFormat={vi.fn()} />))
      .not.toContain("Use the song");
  });
});

describe("Models", () => {
  const advice: FilmAdvice = {
    image: [{ id: "iris", name: "Iris", pictureInput: { use: "none", count: 0, endFrame: false, soundGuide: false } }],
    video: [],
    onGet: () => undefined,
  };
  function models(p: StoryboardProject) {
    return renderToStaticMarkup(
      <FilmAdviceContext.Provider value={advice}>
        <ModelsCard story={story} project={p} imageModels={[{ id: "iris", name: "Iris" }, { id: "klein", name: "FLUX 3 Image Klein" }]}
          videoModels={[{ id: "ltx", name: "LTX-2.3" }]}
          chat={{ chatModels: [{ key: "qwen", label: "Qwen4-35B-A3B", repo: "q/q" }], loadedChatModel: null, onLoadChatModel: vi.fn(async () => undefined) }} />
      </FilmAdviceContext.Provider>,
    );
  }

  it("has one row for every kind of model", () => {
    const html = models(project);
    for (const kind of ["writer", "pictures", "clips", "music", "effects", "voice"]) expect(html).toContain(`data-kind="${kind}"`);
    for (const label of ["Writer", "Pictures", "Clips", "Music", "Effects"]) expect(html).toContain(`>${label}<`);
    expect(html).toContain("Qwen4-35B-A3B");
    expect(html).toContain("FLUX 3 Image Klein");
    expect(html).toContain(">No music<");
    expect(html).toContain(">Clip sound only<");
    expect(html).toContain("Only the sound the clips come with.");
  });

  it("warns on a picture model that takes no reference pictures, and offers Load for a writer that is not loaded", () => {
    const html = models({ ...project, defaults: { ...project.defaults, imageModel: "iris", chatModel: "qwen" } } as StoryboardProject);
    expect(html).toContain("Iris");
    expect(html).toMatch(/words alone|from words/);
    expect(html).toContain(">Load Qwen4-35B-A3B<");
  });

  it("a model that waits for stable-diffusion.cpp and is probably too large is named once: by the picker when chosen, by the ready check on Automatic", () => {
    const fit = { status: "wont-fit", needGb: 60.2, usableGb: 48 };
    const row = (id: string, name: string) => ({ id, name, availableLocally: true, engineMissing: SDCPP_INSTALLABLE, fit });
    const films: FilmAdvice = { image: [row("klein", "Klein")], video: [row("ltx", "LTX-2.5")] };
    const lines = ([["pictures", "klein", "Klein"], ["clips", "ltx", "LTX-2.5"]] as const).map(([id, model, name]) => ({
      id, level: "stop", code: "engine-missing", waiting: { id: model, name, engineMissing: SDCPP_INSTALLABLE, tooLarge: { needGb: 60.2, usableGb: 48 } },
    }));
    const card = (defaults: object) => renderToStaticMarkup(
      <FilmAdviceContext.Provider value={films}>
        <ModelsCard story={story} project={{ ...project, defaults: { ...project.defaults, ...defaults } } as StoryboardProject} ready={{ lines } as unknown as LeadReady}
          imageModels={[{ id: "klein", name: "Klein" }]} videoModels={[{ id: "ltx", name: "LTX-2.5" }]}
          chat={{ chatModels: [], loadedChatModel: null, onLoadChatModel: vi.fn(async () => undefined) }} />
      </FilmAdviceContext.Provider>,
    );
    const times = (html: string, name: string) => html.split(`${name}: This model runs on the stable-diffusion.cpp engine`).length - 1;
    for (const [chosen, name, other, note] of [
      [{ imageModel: "klein", videoModel: null }, "Klein", "LTX-2.5", "clips"],
      [{ imageModel: null, videoModel: "ltx" }, "LTX-2.5", "Klein", "pictures"],
    ] as const) {
      const html = card(chosen);
      expect([times(html, name), times(html, other)]).toEqual([1, 1]);
      expect(html.match(/data-testid="waiting-\w+"/g)).toEqual([`data-testid="waiting-${note}"`]);
    }
  });

  it("splits the music catalogue by kind and keeps a saved model that is not installed", () => {
    const row = (id: string, kind: "music" | "sound", ready: boolean) => ({ id, name: id.toUpperCase(), kind, ready } as unknown as MusicModelVariant);
    const split = audioModelsOf([{ kind: "music", variants: [row("ace", "music", true), row("big", "music", false)] }, { kind: "sound", variants: [row("sa3", "sound", true)] }]);
    expect(split.music.map((m) => m.id)).toEqual(["ace", "big"]);
    expect(split.sound.map((m) => m.id)).toEqual(["sa3"]);
    const name = (n: string) => `${n} (not installed)`;
    expect(audioChoices(split.music, null, name)).toEqual([{ id: "ace", name: "ACE" }]);
    expect(audioChoices(split.music, "big", name)).toEqual([{ id: "big", name: "BIG (not installed)" }, { id: "ace", name: "ACE" }]);
    expect(audioChoices(split.music, "none", name)).toEqual([{ id: "ace", name: "ACE" }]);
  });
});

describe("The film so far", () => {
  it("shows the shots at a glance with Go to shot and the take count", () => {
    const take = (id: string, still: string | null, clip: string | null) => ({ id, still, clip, hashes: { still: id, clip: clip ? `${id}c` : null } });
    const shots = [
      { ...project.shots[0], takes: [take("t1", "a.png", "a.mp4"), take("t2", "a2.png", null)], activeTake: "t1" },
      { ...project.shots[1], takes: [take("t3", "b.png", null)], activeTake: "t3" },
      project.shots[2],
    ];
    const html = renderToStaticMarkup(<FilmSoFar story={story} project={{ ...project, shots } as unknown as StoryboardProject} timeline={timeline} onOpenShot={vi.fn()} />);
    expect(html).toContain("The film so far");
    expect(html.match(/aria-label="Go to shot \d"/g)).toHaveLength(3);
    expect(html).toContain('aria-label="Open shot 1 large"');
    expect(html.match(/contact-sheet__takes/g)).toHaveLength(1);
  });

  it("says the shots show once written when there are none", () => {
    const html = renderToStaticMarkup(<FilmSoFar story={story} project={{ ...project, shots: [] } as StoryboardProject} timeline={timeline} onOpenShot={vi.fn()} />);
    expect(html).toContain("The shots show here once they are written.");
    expect(html).not.toContain("contact-sheet__item");
  });
});

describe("the music's length and model (review M4)", () => {
  it("uses the shots' total, else the length asked, plus 10 s, as the Timeline and the step line do", () => {
    expect(musicSecondsFor([6, 5, 5, 5, 5], 60)).toBe(36);
    expect(musicSecondsFor([], 30)).toBe(40);
    expect(musicSecondsFor([4, 4, 5], 45)).toBe(23);
    expect(musicSecondsFor([], null)).toBe(10);
    expect(musicSecondsFor([400, 400], 60)).toBe(600);
  });

  it("knows whether the film's music model can run here", () => {
    const rows = [{ id: "ace", ready: false }, { id: "flash", ready: true }];
    expect(musicModelReady(null, null)).toBeNull();
    expect(musicModelReady(rows, null)).toBe(true);
    expect(musicModelReady([{ id: "ace", ready: false }], null)).toBe(false);
    expect(musicModelReady(rows, "ace")).toBe(false);
    expect(musicModelReady(rows, "flash")).toBe(true);
  });

  it("with no music model the music line says Not known instead of a time", () => {
    const rows = timeRows({ shots: 2, seconds: 26, musicSeconds: 36, music: "no-model", pictures: estimate({ what: "still", stillSeconds: 60 }), draftClips: null, fullClips: null });
    expect(rows.find((row) => row.id === "music")!.figure).toEqual({ seconds: null, measured: false, why: "no-model" });
    const html = renderToStaticMarkup(<TimeTable rows={rows} draftSize={null} fullSize={{ width: 1920, height: 1080 }} musicModel={null} />);
    expect(html).toMatch(/data-row="music">.*36 s of music.*Not known: no model installed/);
    expect(html).not.toMatch(/data-row="music">((?!<\/tr>).)*Estimated/);
  });
});
