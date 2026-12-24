import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import type { StoryboardGuide, StoryboardProject, StoryboardReadiness, StoryboardReadinessItem, StoryboardTimeline } from "../../../../../types";
import { ExportCheck } from "../ExportCheck";
import { checkList, flowLines, worthALook } from "../exportCheckLogic";

const shot = (id: string, over: Record<string, unknown> = {}) => ({ id, nativeSoundDb: 0, referenceImages: ["fox", "owl"], ...over });
const project = {
  name: "Fox film",
  shots: [shot("a"), shot("b"), shot("c")],
  plan: { brief: "", filmSeconds: 12 },
  song: null,
  references: {
    characters: [
      { id: "fox", name: "Fox", description: "", images: [{ path: "f.png" }] },
      { id: "owl", name: "Owl", description: "a grey owl", images: [] },
      { id: "empty", name: "", description: "", images: [] },
    ],
    places: [], styles: [],
  },
  export: { endCard: true, endText: "" },
} as unknown as StoryboardProject;

const span = (id: string, ready = true) => ({ id, ready });
const timeline = { total: 12, shots: [span("a"), span("b"), span("c")] } as unknown as StoryboardTimeline;

function stage(id: string, code: string) {
  return { id, applies: true, short: { code } };
}
function guide(over: { readiness?: Partial<StoryboardReadiness>; drafts?: string[]; stages?: ReturnType<typeof stage>[] } = {}) {
  return {
    readiness: { ready: true, stops: [], worthFixing: [], forInfo: [], ...over.readiness },
    quality: { target: { width: 1920, height: 1080, fps: 24 }, draftSize: { width: 960, height: 544 }, draftShots: over.drafts ?? [], staleShots: [], takes: {} },
    stages: { stages: over.stages ?? [stage("style", "picked"), stage("timeline", "music-in")] },
  } as unknown as StoryboardGuide;
}
function item(code: StoryboardReadinessItem["code"], action: StoryboardReadinessItem["action"], shotIds: string[] = []): StoryboardReadinessItem {
  return { code, message: `${code} sentence`, shotIds, action, data: {} };
}
const ids = (lines: ReturnType<typeof checkList>) =>
  lines.map((line) => `${line.level}:${line.source === "guide" ? line.code : line.source === "flow" ? line.line.id : line.local.id}`);

describe("Export's count and its style line (review m9, m10)", () => {
  it("counts the lines worth a look, the step line's number", () => {
    const g = guide({ stages: [stage("style", "todo"), stage("timeline", "no-music-yet")] });
    // The unpicked style, Owl with no picture and the missing music: three, though the backend's readiness has none.
    expect(worthALook(project, timeline, g)).toBe(3);
    expect(worthALook({ ...project, references: { characters: [], places: [], styles: [] } } as unknown as StoryboardProject, timeline, guide())).toBe(0);
  });

  it("claims the picked style only for the pictures made here, not for the owner's own", () => {
    const take = (origin: string) => ({ id: "t", still: "s.png", clip: null, origin });
    const own = {
      ...project,
      shots: [
        shot("a", { startFrom: "generate", takes: [take("upload")], activeTake: "t" }),
        shot("b", { startFrom: "generate", takes: [take("batch")], activeTake: "t" }),
        shot("c", { startFrom: "generate", takes: [], activeTake: null }),
      ],
    } as unknown as StoryboardProject;
    const g = guide();
    const style = flowLines(own, timeline, g).find((line) => line.id === "style");
    expect(style).toEqual({ id: "style", state: "picked", uploaded: 1 });
    const lines = checkList(g.readiness, flowLines(own, timeline, g), []);
    const html = renderToStaticMarkup(<ExportCheck project={own} lines={lines} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    expect(html).toContain("The pictures made here follow the picked style; 1 picture of your own keeps its own look.");
    expect(html).not.toContain("Every picture follows the picked style.");
  });
});

describe("a film of own files (SF-18), and letters no font has (SF-02)", () => {
  const own = (id: string, over: Record<string, unknown> = {}) =>
    shot(id, { startFrom: "upload", referenceImages: [], takes: [{ id: "t", still: null, clip: "c.mp4", origin: "upload" }], activeTake: "t", ...over });
  const files = (shots: unknown[]) => ({ ...project, references: { characters: [], places: [], styles: [] }, shots }) as unknown as StoryboardProject;
  const g = guide({ stages: [stage("style", "todo"), stage("timeline", "no-music")] });

  it("asks nothing about style while no shot is made by a model", () => {
    expect(flowLines(files([own("a"), own("b"), own("c")]), timeline, g).map((line) => line.id)).not.toContain("style");
    // One shot to be made has a look to hold.
    expect(flowLines(files([own("a"), own("b"), shot("c", { startFrom: "generate", takes: [], activeTake: null })]), timeline, g).map((line) => line.id)).toContain("style");
  });

  it("names the letters and the texts they are in, in place of the backend's English sentence", () => {
    const missing = guide({ readiness: { worthFixing: [
      { ...item("font-letters", null), data: { letters: "漢 字", parts: "title,captions" } },
      { ...item("font-order", null), data: { parts: "end" } },
    ] } });
    const film = files([own("a"), own("b"), own("c")]);
    const lines = checkList(missing.readiness, flowLines(film, timeline, missing), []);
    expect(ids(lines).filter((id) => id.startsWith("warn"))).toEqual(["warn:fontLetters", "warn:fontOrder"]);
    const html = renderToStaticMarkup(<ExportCheck project={film} lines={lines} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    expect(html).toContain("No font on this computer has these letters of the title card and the captions: 漢 字.");
    expect(html).toContain("cannot set the script of the end card");
    expect(html).not.toContain("sentence");
  });

  it("calls the Editor by its name on a fix that leads there", () => {
    const html = renderToStaticMarkup(<ExportCheck project={project} lines={[{ level: "warn", source: "guide", code: "missing-clips", message: "x", shotIds: [], fix: { kind: "clips", tab: "editor", shotId: null } }]}
      fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    expect(html).toContain("Go to Editor");
  });
});

describe("Export's one check list", () => {
  it("lists every clip, the size, the length, the style, each character, the music, the end title and the clip sound", () => {
    const g = guide();
    const lines = checkList(g.readiness, flowLines(project, timeline, g), [{ id: "loudness", lufs: -16 }]);
    expect(ids(lines)).toEqual([
      "warn:cast",
      "ok:clips-ok", "ok:full-size", "ok:length", "ok:style", "ok:cast", "ok:music",
      "info:endTitle", "info:clipSound", "info:loudness",
    ]);
  });

  it("puts stops first and replaces the backend's drafts item with its own line and fix", () => {
    const g = guide({
      readiness: { ready: false, stops: [item("failed-shots", "retry-failed", ["c"])], worthFixing: [item("drafts", "choose-final", ["a", "b"])] },
      drafts: ["a", "b"],
      stages: [stage("style", "todo"), stage("timeline", "no-music")],
    });
    const lines = checkList(g.readiness, flowLines({ ...project, references: { characters: [], places: [], styles: [] } } as unknown as StoryboardProject, timeline, g), []);
    expect(ids(lines)).toEqual(["stop:failed-shots", "warn:drafts", "warn:style", "ok:clips-ok", "ok:length", "info:music", "info:endTitle", "info:clipSound"]);
    const drafts = lines[1];
    expect(drafts.source === "flow" && drafts.line).toEqual({ id: "drafts", shotIds: ["a", "b"], width: 960, height: 544 });
    expect(lines[0].fix).toEqual({ kind: "storyboard", tab: "pictures", shotId: null });
    expect(lines[2].fix).toEqual({ kind: "style", tab: "style", shotId: null });
  });

  it("keeps clips made when the film was smaller, says their size, and makes them at full size on request (D0306)", () => {
    const g = guide({ drafts: ["c"] });
    g.quality.smallerClips = [{ shotId: "a", width: 1280, height: 720 }, { shotId: "b", width: 1280, height: 720 }];
    const lines = checkList(g.readiness, flowLines(project, timeline, g), []);
    expect(ids(lines)).toEqual(expect.arrayContaining(["warn:drafts", "warn:smaller"]));
    expect(ids(lines)).not.toContain("ok:full-size");
    const html = renderToStaticMarkup(
      <ExportCheck project={project} lines={lines} fullTime={null} smallerTime={{ seconds: 360, measured: true }} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    expect(html).toContain("2 clips were made at 1280 × 720, before the film was set to 1920 × 1080. Make them at full size, or export as they are. Full size takes about");
    expect(html).toMatch(/data-code="smaller"[^]*?Make 2 at full size/);
    g.quality.draftShots = [];
    expect(ids(checkList(g.readiness, flowLines(project, timeline, g), []))).not.toContain("ok:full-size");
  });

  it("names the drafts at the size the clip model made them, not the draft picture size (real run 17 Dec)", () => {
    const g = guide({ readiness: { worthFixing: [item("drafts", "choose-final", ["a"])] }, drafts: ["a"] });
    const withClip = { ...g, quality: { ...g.quality, draftClipSize: { width: 576, height: 320 } } };
    const lines = checkList(withClip.readiness, flowLines({ ...project, references: { characters: [], places: [], styles: [] } } as unknown as StoryboardProject, timeline, withClip), []);
    const drafts = lines.find((line) => line.source === "flow" && line.line.id === "drafts");
    expect(drafts?.source === "flow" && drafts.line).toEqual({ id: "drafts", shotIds: ["a"], width: 576, height: 320 });
  });

  it("names the size the drafts have when the film's clip model is Automatic", () => {
    const g = guide({ readiness: { worthFixing: [item("drafts", "choose-final", ["a"])] }, drafts: ["a"] });
    g.quality.draftClipSize = { width: 640, height: 352 }; // no model is named: the plain half size
    g.quality.takes = { a: { t2: { clip: { width: 704, height: 384 } } } } as unknown as typeof g.quality.takes;
    const film = { ...project, shots: project.shots.map((shot) => (shot.id === "a" ? { ...shot, activeTake: "t2" } : shot)) };
    const drafts = flowLines(film, timeline, g).find((line) => line.id === "drafts");
    expect(drafts).toEqual({ id: "drafts", shotIds: ["a"], width: 704, height: 384 });
  });

  it("warns when the film's length is off the asked length, and sends the fix to Shots", () => {
    const g = guide();
    const lines = checkList(g.readiness, flowLines(project, { ...timeline, total: 20 }, g), []);
    const length = lines.find((line) => line.source === "flow" && line.line.id === "length")!;
    expect(length.level).toBe("warn");
    expect(length.fix).toEqual({ kind: "plan", tab: "shots", shotId: null });
  });

  it("has no clip lines while no shot has a clip", () => {
    const g = guide({ readiness: { ready: false, stops: [item("no-clips", "make-clips")] } });
    const none = { ...timeline, shots: [span("a", false)] } as unknown as StoryboardTimeline;
    const lines = checkList(g.readiness, flowLines(project, none, g), []);
    expect(ids(lines).filter((id) => /clips-ok|full-size|drafts/.test(id))).toEqual([]);
    expect(lines[0].fix).toEqual({ kind: "clips", tab: "clips", shotId: null });
  });
});

describe("the Check card", () => {
  it("marks each line, offers Make N at full size with its estimate, and names the step a fix goes to", () => {
    const g = guide({ drafts: ["a", "b"], stages: [stage("style", "todo"), stage("timeline", "music-in")] });
    const lines = checkList(g.readiness, flowLines(project, timeline, g), []);
    const html = renderToStaticMarkup(
      <ExportCheck project={project} lines={lines} fullTime={{ seconds: 600, measured: false }} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />,
    );
    expect(html).toContain(">Check<");
    expect(html).toContain("2 shots are drafts (960 × 544). Make them at full size, or export as they are.");
    expect(html).toContain("(estimated)");
    expect(html).toContain(">Make 2 at full size</button>");
    expect(html).toContain(">Go to Style</button>");
    expect(html).toContain(">Go to Cast</button>");
    expect(html).toContain("Owl: no picture picked, so the look can change between shots.");
    expect(html).toContain("Fox: a picked picture, so the look holds in every shot.");
    expect(html).toContain("The title shows at the end: Fox film.");
    expect(html).toContain("Nothing stops the export.");
    expect(html).toContain('data-level="warn"');
    expect(html).toContain("Worth fixing:");
  });

  it("keeps what stops the export or is worth fixing in view, and counts the rest on a closed Details group", () => {
    const g = guide({ drafts: ["a", "b"], stages: [stage("style", "todo"), stage("timeline", "music-in")] });
    const lines = checkList(g.readiness, flowLines(project, timeline, g), [{ id: "loudness", lufs: -16 }]);
    const html = renderToStaticMarkup(<ExportCheck project={project} lines={lines} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    const [shown, details] = html.split("<details");
    expect(shown.match(/data-level="[a-z]+"/g)).toEqual(['data-level="warn"', 'data-level="warn"', 'data-level="warn"']);
    expect(details).toMatch(/^[^>]*id="disclosure-export-check-details"/);
    expect(details.split(">")[0]).not.toContain("open");
    expect(details).toContain("4 checks are fine · 3 notes");
    expect(details).not.toMatch(/data-level="(warn|stop)"/);
    expect(details.match(/data-level="(ok|info)"/g)).toHaveLength(7);
  });

  it("has no Details group when every line needs a look", () => {
    const g = guide({ readiness: { ready: false, stops: [item("no-shots", "plan-shots")] } });
    const html = renderToStaticMarkup(<ExportCheck project={project} lines={checkList(g.readiness, [], [])} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    expect(html).not.toContain("<details");
  });

  it("says to fix the stops first when one is there", () => {
    const g = guide({ readiness: { ready: false, stops: [item("no-shots", "plan-shots")] } });
    const html = renderToStaticMarkup(
      <ExportCheck project={project} lines={checkList(g.readiness, [], [])} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />,
    );
    expect(html).toContain("Fix the lines marked Stops the export first.");
    expect(html).toContain("The project has no shots yet.");
  });
});

describe("the film's length (review M3)", () => {
  it("says what the export writes, the planned seconds and the length asked, and sends the fix to Clips", () => {
    const g = { ...guide(), length: { made: 10, planned: 26, asked: 60, leftOut: ["b", "c", "d"] } } as StoryboardGuide;
    const p = { ...project, plan: { brief: "", filmSeconds: 60 } } as unknown as StoryboardProject;
    const lines = checkList(g.readiness, flowLines(p, { ...timeline, total: 25 }, g), []);
    const length = lines.find((line) => line.source === "flow" && line.line.id === "length")!;
    expect(length.source === "flow" && length.line).toEqual({ id: "length", seconds: 10, cards: 0, planned: 26, target: 60, leftOut: 3 });
    expect(length.level).toBe("warn");
    expect(length.fix).toEqual({ kind: "clips", tab: "clips", shotId: null });
  });

  it("without the backend's figure counts only the shots marked ready", () => {
    const g = guide();
    const spans = { total: 12, shots: [{ id: "a", ready: true, duration: 4 }, { id: "b", ready: false, duration: 4 }, { id: "c", ready: true, duration: 4 }] };
    const lines = flowLines(project, spans as unknown as StoryboardTimeline, g);
    expect(lines.find((line) => line.id === "length")).toEqual({ id: "length", seconds: 8, cards: 0, planned: 0, target: 12, leftOut: 1 });
  });

  it("compares the film without its title cards, and says what they add (ST-14)", () => {
    const check = (made: number, cards: number) => {
      const g = { ...guide(), length: { made, cards, planned: 20, asked: 20, leftOut: [] } } as StoryboardGuide;
      const p = { ...project, plan: { brief: "", filmSeconds: 20 } } as unknown as StoryboardProject;
      const lines = checkList(g.readiness, flowLines(p, timeline, g), []);
      return {
        line: lines.find((line) => line.source === "flow" && line.line.id === "length")!,
        html: renderToStaticMarkup(<ExportCheck project={p} lines={lines} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />),
      };
    };
    const asked = check(22, 2);
    expect(asked.line.level).toBe("ok");
    expect(asked.line.fix).toBeNull();
    expect(asked.html).toContain("The film runs 20 s, as asked. Title and end cards add 2 s.");
    // Two cards of 5 s on a film that is really too long: the shots' own length is what is wrong.
    const long = check(34, 10);
    expect(long.line.level).toBe("warn");
    expect(long.html).toContain("The film runs 24 s; 20 s was asked. Title and end cards add 10 s.");
    expect(check(20, 0).html).not.toContain("end cards add");
  });

  it("the card names the made, planned and asked lengths", () => {
    const g = { ...guide(), length: { made: 10, planned: 26, asked: 60, leftOut: ["b", "c", "d"] } } as StoryboardGuide;
    const p = { ...project, plan: { brief: "", filmSeconds: 60 } } as unknown as StoryboardProject;
    const html = renderToStaticMarkup(<ExportCheck project={p} lines={checkList(g.readiness, flowLines(p, timeline, g), [])} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    expect(html).toContain("The film runs 10 s of the 26 s planned; 1 min was asked. 3 shots have no clip yet and are left out.");
  });
});

describe("a title card with no title (ST-15)", () => {
  const check = (titleAsk: StoryboardGuide["titleAsk"]) => {
    const g = { ...guide(), titleAsk } as StoryboardGuide;
    const p = { ...project, name: "A 20 second trailer" } as StoryboardProject;
    const lines = checkList(g.readiness, flowLines(p, timeline, g), []);
    return { lines, html: renderToStaticMarkup(<ExportCheck project={p} lines={lines} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />) };
  };

  it("asks for a title, with Go to Overview, instead of calling a description the title", () => {
    const shown = check({ cards: ["endCard"], on: true });
    expect(ids(shown.lines)).toContain("warn:noTitle");
    expect(ids(shown.lines)).not.toContain("info:endTitle");
    expect(shown.html).toContain("A title card shows &quot;A 20 second trailer&quot;, which says what the film is, not its title.");
    expect(shown.html).toMatch(/data-code="noTitle"[^]*?Go to Overview/);
    expect(check({ cards: ["endCard"], on: false }).html).toContain("The brief asks for a title card, and the film has no title yet, so the card is left out.");
  });

  it("asks nothing when the film has a title", () => {
    expect(ids(check(null).lines)).not.toContain("warn:noTitle");
    expect(ids(check(null).lines)).toContain("info:endTitle");
  });
});

describe("lines with no voice (ST-10)", () => {
  const line = (id: string, over: Record<string, unknown> = {}) => ({ id, text: "Go now.", speaker: null, clipId: null, voiceUsed: null, ...over });
  const talking = (lines: ReturnType<typeof line>[], over: Record<string, unknown> = {}) => ({
    ...project,
    defaults: { voice: null },
    audio: [{ id: "spoken", kind: "voice", status: "ok" }],
    references: { characters: [{ id: "fox", name: "Fox", description: "", images: [{ path: "f.png" }], voice: null }], places: [], styles: [] },
    shots: [shot("a", { takes: [{ id: "t", clip: "c.mp4" }], activeTake: "t", startFrom: "upload", lines })],
    ...over,
  }) as unknown as StoryboardProject;
  const found = (p: StoryboardProject) => {
    const g = guide();
    const lines = checkList(g.readiness, flowLines(p, timeline, g), []);
    return {
      line: lines.find((item) => item.source === "flow" && item.line.id === "silentLines"),
      html: renderToStaticMarkup(<ExportCheck project={p} lines={lines} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />),
    };
  };

  it("says how many are silent, and sends a character with no voice to Cast", () => {
    const one = found(talking([line("l1", { speaker: "fox" }), line("l2", { clipId: "spoken" })]));
    expect(one.line).toMatchObject({ level: "warn", line: { id: "silentLines", n: 1 }, fix: { tab: "cast" } });
    expect(one.html).toContain("1 line has no voice, so it is silent in the film.");
    expect(one.html).toMatch(/data-code="silentLines"[^]*?Go to Cast/);
    expect(found(talking([line("l1", { speaker: "fox" }), line("l2")])).html).toContain("2 lines have no voice, so they are silent in the film.");
  });

  it("sends the narrator's unspoken line to Timeline, where the lines are spoken", () => {
    expect(found(talking([line("l1")])).line?.fix?.tab).toBe("timeline");
  });

  it("says nothing for spoken lines, lines the clip says, or a film cut to its song", () => {
    expect(found(talking([line("l2", { clipId: "spoken" })])).line).toBeUndefined();
    const said = [line("l1", { speaker: "fox" })];
    const shots = [shot("a", { takes: [{ id: "t", clip: "c.mp4", speech: { ok: true, lines: [{ id: "l1", text: "Go now." }] } }], activeTake: "t", lines: said })];
    expect(found(talking(said, { shots })).line).toBeUndefined();
    expect(found(talking(said, { song: { seconds: 12 } })).line).toBeUndefined();
  });
});

describe("the cast in the check (design review M1, M5)", () => {
  it("names people the shots use who are not in the cast, worth fixing, with Go to Cast", () => {
    const named = {
      ...project,
      plan: { brief: "Ada, a beekeeper, and Felix take a swarm.", filmSeconds: 12 },
      shots: [shot("a", { stillPrompt: "Ada's hands lift the frame." }), shot("b", { stillPrompt: "Felix watches." }), shot("c")],
    } as unknown as StoryboardProject;
    const g = guide();
    const line = flowLines(named, timeline, g).find((l) => l.id === "uncast");
    expect(line).toEqual({ id: "uncast", names: ["Ada", "Felix"], shotIds: ["a", "b"] });
    const lines = checkList(g.readiness, flowLines(named, timeline, g), []);
    expect(ids(lines)).toContain("warn:uncast");
    const html = renderToStaticMarkup(<ExportCheck project={named} lines={lines} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    expect(html).toContain("Ada and Felix are named in 2 shots and are not in the cast, so a face can change from shot to shot.");
    expect(html).toMatch(/data-code="uncast"[^]*?Go to Cast/);
    expect(worthALook(named, timeline, g)).toBe(2); // Owl without a picture, and the people not in the cast
  });

  it("a character in none of the shots is for your information, not worth fixing", () => {
    const owlOut = { ...project, shots: [shot("a", { referenceImages: ["fox"] }), shot("b", { referenceImages: ["fox"] }), shot("c", { referenceImages: ["fox"] })] } as unknown as StoryboardProject;
    const g = guide();
    const lines = checkList(g.readiness, flowLines(owlOut, timeline, g), []);
    expect(ids(lines)).not.toContain("warn:cast");
    expect(ids(lines)).toContain("info:cast");
    const html = renderToStaticMarkup(<ExportCheck project={owlOut} lines={lines} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    expect(html).toContain("Owl is in none of the shots.");
    expect(worthALook(owlOut, timeline, g)).toBe(0);
  });
});

describe("spoken lines that run late (D0257)", () => {
  it("is worth fixing, with Go to Shots, when lines run past the film's end or past their shot", () => {
    const g = { ...guide(), lines: { pastShot: ["c"], pastEnd: 3, cutSeconds: 3.5 } } as unknown as StoryboardGuide;
    const lines = checkList(g.readiness, flowLines(project, timeline, g), []);
    expect(ids(lines)).toContain("warn:linesLate");
    const html = renderToStaticMarkup(<ExportCheck project={project} lines={lines} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    expect(html).toContain("3 spoken lines run past the end of the film, so 3.5 s of speech is cut off.");
    expect(html).toMatch(/data-code="linesLate"[^]*?Go to Shots/);
    const past = { ...guide(), lines: { pastShot: ["a", "b"], pastEnd: 0, cutSeconds: 0 } } as unknown as StoryboardGuide;
    const shotHtml = renderToStaticMarkup(<ExportCheck project={project} lines={checkList(past.readiness, flowLines(project, timeline, past), [])} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    expect(shotHtml).toContain("The lines of 2 shots run on past their end and are heard over the next shot.");
    const fits = { ...guide(), lines: { pastShot: [], pastEnd: 0, cutSeconds: 0 } } as unknown as StoryboardGuide;
    expect(ids(checkList(fits.readiness, flowLines(project, timeline, fits), []))).not.toContain("warn:linesLate");
  });
});

describe("pictures of an older film that may not match the words", () => {
  it("names the shots, with the way to Pictures", () => {
    const g = { ...guide(), unsurePictures: ["b"] } as unknown as StoryboardGuide;
    const lines = checkList(g.readiness, flowLines(project, timeline, g), []);
    expect(ids(lines)).toContain("warn:unsurePictures");
    const html = renderToStaticMarkup(<ExportCheck project={project} lines={lines} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    expect(html).toContain("The picture of shot 2 may not match its words or the picture model. On Pictures, make a new one or keep it.");
    expect(html).toMatch(/data-code="unsurePictures"[^]*?Go to Pictures/);
    const sure = { ...guide(), unsurePictures: [] } as unknown as StoryboardGuide;
    expect(ids(checkList(sure.readiness, flowLines(project, timeline, sure), []))).not.toContain("warn:unsurePictures");
  });
});

describe("clips made without their shot picture (B1525 fix D)", () => {
  it("warns with Go to Pictures and never says the cast or style look holds", () => {
    const g = { ...guide(), noPicture: ["a", "c"] } as unknown as StoryboardGuide;
    const lines = checkList(g.readiness, flowLines(project, timeline, g), []);
    expect(ids(lines)).toContain("warn:noPicture");
    expect(ids(lines)).not.toContain("ok:style");
    expect(ids(lines)).not.toContain("ok:cast");
    const html = renderToStaticMarkup(<ExportCheck project={project} lines={lines} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    expect(html).toContain("Shots 1, 3 have clips made from words alone, with no shot picture, so the cast and style pictures were not used there");
    expect(html).toMatch(/data-code="noPicture"[^]*?Go to Pictures/);
    expect(html).not.toContain("the look holds in every shot");
    expect(html).not.toContain("Every picture follows the picked style.");
    // Owl has no picture: that line still says so.
    expect(html).toContain("Owl: no picture picked");
  });

  it("keeps the usual lines when every clip came from its picture", () => {
    const g = { ...guide(), noPicture: [] } as unknown as StoryboardGuide;
    const lines = ids(checkList(g.readiness, flowLines(project, timeline, g), []));
    expect(lines).not.toContain("warn:noPicture");
    expect(lines).toContain("ok:style");
    expect(lines).toContain("ok:cast");
  });
});

describe("Back to the song alone (B1581)", () => {
  const g = guide({ readiness: { worthFixing: [item("song-lines", "song-lines-out")] } });
  const lines = checkList(g.readiness, [], []);

  it("puts the way-back button on the song-lines line when the tab gives the action", () => {
    const onOut = vi.fn();
    const html = renderToStaticMarkup(<ExportCheck project={project} lines={lines} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} onSongLinesOut={onOut} />);
    expect(html).toContain("song-lines sentence");
    expect(html).toContain("Back to the song alone");
  });

  it("shows the line without a button when there is no action to run", () => {
    const html = renderToStaticMarkup(<ExportCheck project={project} lines={lines} fullTime={null} busy={false} onFix={vi.fn()} onMakeFull={vi.fn()} />);
    expect(html).toContain("song-lines sentence");
    expect(html).not.toContain("Back to the song alone");
  });
});
