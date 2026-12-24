import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type {
  StoryboardAudioClip,
  StoryboardProject,
  StoryboardRenderJob,
  StoryboardShot,
  StoryboardTimeline,
} from "../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import type { UseStoryboardResult } from "../../useStoryboard";
import { ClipInspector, ShotInspector } from "../ClipInspector";
import { CaptionsPanel } from "../CaptionsPanel";
import { AiLabelNotice, ExportPanel, filmChangedSince, RenderProgress, type ExportPanelProps } from "../ExportPanel";
import { MixerTab } from "../MixerTab";
import { Timeline } from "../Timeline";
import { Transport } from "../Transport";
import { buildLanes } from "../timelineGeometry";

const noop = () => undefined;
const asyncNoop = async () => true;

function clip(extra: Partial<StoryboardAudioClip> = {}): StoryboardAudioClip {
  return {
    id: "a1", kind: "music",
    source: { path: "media/audio/a1.wav", hash: "h", measuredSeconds: 10, clonedVoice: false, label: "lo-fi piano" },
    anchor: { shotId: "s1", offset: 0.5 }, start: null, trimIn: 0, trimOut: null, gainDb: -6, fadeIn: 0.5, fadeOut: 1.5,
    duck: true, loop: false, status: "ok", ...extra,
  };
}

function shot(id: string, title: string, extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id, order: 0, title, status: "done", stillPrompt: "", motionPrompt: "", referenceImages: [], startFrom: "generate",
    endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null, speed: 1,
    takes: [{ id: "t", still: null, clip: `media/${id}/t/clip.mp4`, hashes: { clip: "hh" }, settings: {}, measuredSeconds: 4, createdAt: 0, origin: "upload", basis: null }],
    activeTake: "t", transition: { type: "cut", seconds: 0 }, nativeSoundDb: -3, redo: false, ...extra,
  };
}

function project(extra: Partial<StoryboardProject> = {}): StoryboardProject {
  return {
    schemaVersion: 1, revision: 4, id: "abc", name: "Lighthouse", createdAt: 0,
    defaults: { width: 1280, height: 720, fps: 24, imageModel: null, videoModel: null, voice: null, exportPreset: "16:9", resolution: "720p" },
    references: { characters: [], places: [] },
    shots: [shot("s1", "Arrival"), shot("s2", "")],
    audio: [clip()],
    export: { aiLabel: { embedTag: true }, loudnessLufs: -14, captionsSrt: false, captionsBurn: false, stems: false, upscale: "none" },
    captions: [],
    batches: [], undoStack: [], redoStack: [], ...extra,
  };
}

function timeline(): StoryboardTimeline {
  return {
    total: 8,
    shots: [
      { id: "s1", start: 0, end: 4, duration: 4, source_in: 0, source_out: 4, transition_type: "cut", transition_seconds: 0, measured: true, ready: true },
      { id: "s2", start: 3.5, end: 8, duration: 4.5, source_in: 0, source_out: 4.5, transition_type: "crossfade", transition_seconds: 0.5, measured: true, ready: true },
    ],
    audio: [{ id: "a1", start: 0.5, duration: 7.5, trim_in: 0, end: 8 }],
    problems: [],
  };
}

describe("Transport", () => {
  const base = { playing: false, timeS: 12.4, durationS: 32.4, loop: false, canPlay: true, canZoomIn: true, canZoomOut: true, onPlay: noop, onStop: noop, onLoop: noop, onZoom: noop };

  it("shows the time readout and play, stop, loop and zoom controls", () => {
    const html = renderToStaticMarkup(<Transport {...base} />);
    expect(html).toContain("00:12.4 / 00:32.4");
    for (const label of ["Play", "Stop", "Loop", "Zoom in", "Zoom out"]) expect(html).toContain(`aria-label="${label}"`);
  });

  it("offers Pause while playing and marks Loop pressed", () => {
    const html = renderToStaticMarkup(<Transport {...base} playing loop />);
    expect(html).toContain('aria-label="Pause"');
    expect(html).toContain('aria-pressed="true"');
  });

  it("disables play and stop until a preview has been rendered, and explains why", () => {
    const html = renderToStaticMarkup(<Transport {...base} canPlay={false} />);
    expect(html).toContain("Render a preview to play the film.");
    expect(html.match(/disabled=""/g)?.length).toBe(2);
  });

  it("disables zoom at the ends of the range", () => {
    const html = renderToStaticMarkup(<Transport {...base} canZoomIn={false} canZoomOut={false} />);
    expect(html.match(/disabled=""/g)?.length).toBe(2);
  });
});

describe("Timeline", () => {
  const p = project({ audio: [clip(), clip({ id: "a2", kind: "voice", anchor: null, start: 1, source: { path: "media/audio/a2.wav", hash: null, measuredSeconds: 2, clonedVoice: false, label: "Some nights" }, duck: false, gainDb: 0 }), clip({ id: "a3", kind: "sfx", status: "missing", source: { path: "media/audio/a3.wav", hash: null, measuredSeconds: 2, clonedVoice: false, label: "thunder" }, anchor: null, start: 5, duck: false })] });
  const tl = { ...timeline(), audio: [...timeline().audio, { id: "a2", start: 1, duration: 2, trim_in: 0, end: 3 }] };
  const lanes = buildLanes(p, tl);
  const labels = { picture: "Picture", native: "Shot sound", voice: "Voice", sfx: "Effects", music: "Music" } as const;
  const html = renderToStaticMarkup(
    <Timeline
      projectId="abc" durationS={8} pxPerSecond={40} playheadS={2} lanes={lanes} laneLabels={labels} selectedId="a1" selectedType="clip"
      onSelect={noop} onCommit={noop} onRelink={noop} onKeyDown={noop} onAdd={noop} onSeek={noop} onClearSelection={noop}
    />,
  );

  it("draws the ruler, five lanes as lists and an add button on each audio lane", () => {
    expect(html).toContain("time-ruler");
    expect((html.match(/role="list"/g) ?? []).length).toBe(5);
    for (const name of ["Picture", "Shot sound", "Voice", "Effects", "Music"]) expect(html).toContain(`aria-label="${name}"`);
    expect(html).toContain('aria-label="Add audio to Voice"');
    expect(html).toContain('aria-label="Add audio to Music"');
    expect(html).not.toContain('aria-label="Add audio to Picture"');
    expect(html).not.toContain('aria-label="Add audio to Shot sound"');
  });

  it("places blocks with custom properties from time and zoom, and the playhead from its time", () => {
    expect(html).toContain("--timeline-w:");
    expect(html).toContain("--playhead-x:80"); // 2 s at 40 px/s
    expect(html).toContain("--clip-x:20"); // the music clip: 0.5 s at 40 px/s
    expect(html).toContain("--clip-w:300"); // 7.5 s at 40 px/s
  });

  it("gives each clip the spec's screen reader label", () => {
    expect(html).toContain('aria-label="Music, lo-fi piano, from 0.5 to 8 seconds, -6 dB"');
    expect(html).toContain('aria-label="Voice, Some nights, from 1 to 3 seconds, 0 dB"');
  });

  it("marks the selected, ducked and missing clips and offers Relink on the missing one", () => {
    expect(html).toContain("timeline__clip--selected");
    expect(html).toContain("timeline__clip--ducked");
    expect(html).toContain("timeline__clip--missing");
    expect(html).toContain("Missing");
    expect(html).toContain("Relink");
  });

  it("shades the ducked music where voice plays and marks the crossfade overlap", () => {
    expect(html).toContain("timeline__duck");
    expect(html).toContain("timeline__xfade");
  });

  it("shows each shot's sound level and a Reading… state before peaks arrive", () => {
    expect(html).toContain("-3 dB");
    expect(html).toContain("timeline__level-fill");
    expect(html).toContain("Reading…");
  });

  it("has trim handles on editable audio clips only", () => {
    expect(html).toContain("timeline__clip-handle--start");
    expect(html).toContain("timeline__clip-handle--end");
    const picture = renderToStaticMarkup(
      <Timeline
        projectId="abc" durationS={8} pxPerSecond={40} playheadS={0} lanes={lanes.filter((l) => l.id === "picture")} laneLabels={labels}
        selectedId={null} selectedType={null} onSelect={noop} onCommit={noop} onRelink={noop} onKeyDown={noop} onAdd={noop} onSeek={noop} onClearSelection={noop}
      />,
    );
    expect(picture).not.toContain("timeline__clip-handle");
  });
});

describe("ClipInspector", () => {
  const shots = [shot("s1", "Arrival"), shot("s2", "")];
  const spans = timeline().shots;
  const props = { shots, shotSpans: spans, disabled: false, op: asyncNoop as never, onRemove: noop, onClose: noop };
  const span = { start: 0.5, duration: 7.5, end: 8, approximate: false };

  it("is a labelled region with gain, fades, trim, duck, loop, anchor and remove", () => {
    const html = renderToStaticMarkup(<ClipInspector clip={clip()} span={span} {...props} />);
    expect(html).toContain('role="region"');
    expect(html).toContain('aria-label="Selected clip"');
    for (const text of ["Gain", "Fade in", "Fade out", "Duck under voice", "Loop to fill", "Anchor", "Offset", "Remove from lane"]) {
      expect(html).toContain(text);
    }
    expect(html).toContain("-6 dB");
    expect(html).toContain("Shot 1: Arrival");
    expect(html).toContain("Shot 2: Shot 2");
  });

  it("offers the film start instead of an offset when the clip is not anchored", () => {
    const html = renderToStaticMarkup(<ClipInspector clip={clip({ anchor: null, start: 3 })} span={span} {...props} />);
    expect(html).toContain("Starts at");
    expect(html).not.toContain("Moves with shot");
  });

  it("cannot duck a voice clip and cannot trim the end of a looping one", () => {
    const voice = renderToStaticMarkup(<ClipInspector clip={clip({ kind: "voice", duck: false })} span={span} {...props} />);
    expect(voice).toMatch(/<input type="checkbox"[^>]*disabled=""[^>]*\/>\s*<svg/);
    const looped = renderToStaticMarkup(<ClipInspector clip={clip({ loop: true })} span={span} {...props} />);
    expect(looped.match(/disabled=""/g)?.length).toBeGreaterThanOrEqual(1);
  });

  it("locks every field while an edit is in flight, but not the level, which would lose the focus", () => {
    const html = renderToStaticMarkup(<ClipInspector clip={clip()} span={span} {...props} disabled />);
    expect(html).toMatch(/<input type="range"(?![^>]*disabled)[^>]*aria-label="Gain"/);
    expect(html.match(/disabled=""/g)?.length).toBeGreaterThan(6);
  });

  it("shows the shot's own sound level for a selected shot", () => {
    const html = renderToStaticMarkup(
      <ShotInspector shot={shots[1]} index={1} span={spans[1]} disabled={false} op={asyncNoop as never} onOpenBoard={noop} onClose={noop} />,
    );
    expect(html).toContain("Shot sound level for shot 2");
    expect(html).toContain("-3 dB");
    expect(html).toContain("Open the shot");
    expect(html).toContain("From 3.5 s, 4.5 s long");
  });
});

describe("AiLabelNotice and ExportPanel", () => {
  it("shows the tag switch on by default", () => {
    const html = renderToStaticMarkup(<AiLabelNotice metadata forced={false} onChange={noop} />);
    expect(html).toContain("Add a machine-readable AI tag");
    expect(html).not.toContain("end card");
    expect(html).toContain('role="switch"');
    expect(html).toMatch(/role="switch" checked=""/);
    expect(html).not.toContain("cloned voice");
  });

  it("locks the tag on and says why when a cloned voice is in the project", () => {
    const html = renderToStaticMarkup(<AiLabelNotice metadata forced onChange={noop} />);
    expect(html).toMatch(/role="switch" disabled="" checked=""/);
    expect(html).toContain("This project uses a cloned voice, so the AI tag is always written.");
  });

  function panel(overrides: Partial<ExportPanelProps> = {}) {
    const props: ExportPanelProps = {
      project: project(), filmSeconds: 8, empty: false, rendering: false, exportJob: null, startedAt: 0, result: null, disabled: false,
      revealLabel: "Download", copied: false, onPreset: noop, onUpscale: noop, onAiLabel: noop, onLoudness: noop, onExport: noop, onCaptionOptions: noop, editor: { busy: false, file: null, warnings: [], error: null }, onEditorExport: noop, onCancel: noop, onReveal: noop, onCopyPath: noop,
      ...overrides,
    };
    return renderToStaticMarkup(<ExportPanel {...props} />);
  }

  it("says the shape set on Overview with its pixels, offers another only on asking, and puts the settings before Export (B1533 m11)", () => {
    const html = panel();
    expect(html).toContain("16:9 Widescreen · 1280 × 720 px, as set on Overview.");
    expect(html).toContain("Export in another shape");
    expect(html).not.toContain('aria-label="9:16"');
    expect(panel({ project: project({ defaults: { ...project().defaults, width: 1080, height: 1350, exportPreset: "4:5" } }) })).toContain("4:5 Portrait post · 1080 × 1350 px");
    expect(html.indexOf("Upscale")).toBeLessThan(html.indexOf("Export MP4"));
    expect(html.indexOf("Captions and extras")).toBeLessThan(html.indexOf("Export MP4"));
  });

  it("shows the loudness target, the caption and stem switches, and an unknown run estimate", () => {
    const html = panel();
    expect(html).toContain('value="-14"');
    expect(html).toContain("LUFS");
    expect(html).toMatch(/<fieldset class="export-panel__captions">/);
    expect(html).toContain("SRT file");
    expect(html).toContain("Burn in");
    expect(html).toMatch(/<fieldset class="export-panel__more">.*Audio lanes as separate files/);
    expect(html).not.toContain("Captions are coming");
    expect(html).toContain("Export for an editor (.otio)");
    expect(html).not.toContain("until the first run"); // never known here, so never promised (ST-19)
    expect(html).toContain("Export MP4");
  });

  it("offers to resume an interrupted export and says how many shots are kept", () => {
    const interrupted: StoryboardRenderJob = {
      renderId: "r", projectId: "abc", preview: false, state: "interrupted", progress: 0.4, message: "shots",
      resumable: true, shotsReady: 2, shotsTotal: 3,
    };
    const html = panel({ exportJob: interrupted });
    expect(html).toContain("The export was interrupted.");
    expect(html).toContain("2 of 3 shots are already done and will be reused.");
    expect(html).toContain("Resume export");
    expect(panel({ exportJob: { ...interrupted, resumable: false } })).not.toContain("Resume export");
  });

  it("lists the files written next to a finished export", () => {
    const done: StoryboardRenderJob = {
      renderId: "r", projectId: "abc", preview: false, state: "done", progress: 1, message: "", file: "exports/film.mp4",
      extras: ["exports/film.srt", "exports/film-stem-voice.wav"], warnings: ["Captions were not burned in."],
    };
    const html = panel({ result: { job: done, bytes: 1000 } });
    expect(html).toContain("film-stem-voice.wav");
    expect(html).toContain("film.srt");
    expect(html).toContain("Captions were not burned in.");
  });

  it("gives the file's own length and says when the film changed since it was written (B1548)", () => {
    const done: StoryboardRenderJob = {
      renderId: "r", projectId: "abc", preview: false, state: "done", progress: 1, message: "", file: "exports/film.mp4",
      filmKey: "old", filmSeconds: 20, shotCount: 5,
    };
    const same = panel({ result: { job: done, bytes: 1000, changed: false } });
    expect(same).toContain("00:20");
    expect(same).not.toContain("The film changed since this export");
    expect(panel({ result: { job: done, bytes: 1000, changed: true } })).toContain("The film changed since this export.");
    expect(filmChangedSince(done, "new")).toBe(true);
    expect(filmChangedSince(done, "old")).toBe(false);
    expect(filmChangedSince({ filmKey: undefined }, "new")).toBe(false); // an export made before keys: no claim
  });

  it("cannot export an empty film or while a render runs", () => {
    // The disabled button says why, right under it.
    expect(panel({ empty: true })).toMatch(/class="primary-button" disabled="" aria-describedby="export-why">Export MP4/);
    expect(panel({ empty: true })).toContain("Nothing to export yet: no shot has a clip.");
    expect(panel({ rendering: true })).toMatch(/class="primary-button" disabled="" aria-describedby="export-why">Export MP4/);
    expect(panel({ rendering: true })).toContain("A render is running.");
  });

  it("shows progress and Cancel while an export runs", () => {
    const running: StoryboardRenderJob = { renderId: "r", projectId: "abc", preview: false, state: "running", progress: 0.4, message: "join" };
    const html = panel({ exportJob: running, rendering: true });
    expect(html).toContain("Cancel export");
    expect(html).toContain("live-progress--storyboard");
    for (const phase of ["Normalise shots", "Join", "Mix sound", "Encode"]) expect(html).toContain(phase);
    expect(html).not.toContain(">Export MP4<");
  });

  it("shows the result card with size, length and the file actions", () => {
    const done: StoryboardRenderJob = { renderId: "r", projectId: "abc", preview: false, state: "done", progress: 1, message: "mix", file: "exports/Lighthouse-1.mp4" };
    const html = panel({ result: { job: done, bytes: 49_283_072 } });
    expect(html).toContain("Exported · 49.3 MB · 00:08");
    expect(html).toContain("Lighthouse-1.mp4");
    expect(html).toContain("Download");
    expect(html).toContain("Copy path");
    expect(panel({ result: { job: done, bytes: null }, copied: true })).toContain("Copied");
  });

  it("says a failed export wrote nothing and offers Retry and the technical detail", () => {
    const failed: StoryboardRenderJob = { renderId: "r", projectId: "abc", preview: false, state: "failed", progress: 0.2, message: "mix", error: "RenderError: boom" };
    const html = panel({ exportJob: failed });
    expect(html).toContain("Export failed. Nothing was written.");
    expect(html).toContain("RenderError: boom");
    expect(html).toContain("Retry");
  });

  it("says that a film with nothing generated in it gets no AI tag, and a cloned voice still does (VID-06)", () => {
    const own = panel({ generated: false });
    expect(own).toContain("No AI tag · No captions");
    expect(own).toContain("Nothing in this film was generated, so no AI tag is written.");
    expect(panel({ generated: true })).toContain(">AI tag · No captions");
    const cloned = project();
    cloned.audio[0].source.clonedVoice = true;
    const html = panel({ generated: false, project: cloned });
    expect(html).toContain(">AI tag · No captions");
    expect(html).toContain("so the AI tag is always written.");
  });

  it("names the shot that stopped the export by its place and title now (VID-04)", () => {
    const failed = (failedShot: StoryboardRenderJob["failedShot"]): StoryboardRenderJob =>
      ({ renderId: "r", projectId: "abc", preview: false, state: "failed", progress: 0.2, message: "shots", error: "ShotRenderError: moov atom not found", failedShot });
    const html = panel({ exportJob: failed({ id: "s1", number: 9, title: "Older name", unreadable: true }) });
    expect(html).toContain("The export stopped at &quot;Shot 1: Arrival&quot;: its file cannot be read.");
    expect(html).toMatch(/<details class="debug-details"><summary>Technical details<\/summary><pre>ShotRenderError: moov atom not found<\/pre>/);
    // A shot taken out since keeps the name it had; one without a title has its place alone.
    expect(panel({ exportJob: failed({ id: "gone", number: 9, title: "Older name", unreadable: false }) }))
      .toContain("The export stopped at &quot;Shot 9: Older name&quot;. Nothing was written.");
    expect(panel({ exportJob: failed({ id: "gone", number: 9, title: "", unreadable: false }) })).toContain("&quot;Shot 9&quot;.");
  });

  it("puts the render progress on the storyboard accent for a preview too", () => {
    const job: StoryboardRenderJob = { renderId: "r", projectId: "abc", preview: true, state: "running", progress: 0.5, message: "shots" };
    const html = renderToStaticMarkup(<RenderProgress job={job} startedAt={0} filmSeconds={20} title="Rendering preview…" />);
    expect(html).toContain("Rendering preview…");
    expect(html).toContain("live-progress--storyboard");
  });
});

function story(overrides: Partial<UseStoryboardResult> = {}): UseStoryboardResult {
  return {
    projectId: "abc", project: project(), timeline: timeline(), loading: false, error: null, notFound: false, notice: null, dismissNotice: noop,
    busy: false, batch: null, opFrom: asyncNoop as never, reload: asyncNoop as never, op: asyncNoop as never, undo: asyncNoop as never, redo: asyncNoop as never,
    startBatch: asyncNoop as never, cancelBatch: asyncNoop as never, ...overrides,
  };
}

describe("MixerTab (a tab of the project shell)", () => {
  const render = (s: UseStoryboardResult) =>
    renderToStaticMarkup(<MixerTab story={s} project={s.project as StoryboardProject} timeline={s.timeline as StoryboardTimeline} onOpenShot={noop} />);

  it("says there is nothing to mix for a project with no shots", () => {
    const html = render(story({ project: project({ shots: [], audio: [] }), timeline: { total: 0, shots: [], audio: [], problems: [] } }));
    expect(html).toContain("Nothing to mix yet. Make clips on the Clips step first.");
    expect(html).toContain("Open Clips");
    expect(html).not.toContain("timeline__inner");
  });

  it("shows the summary, preview size, lanes, transport and inspector hint, and no export panel", () => {
    const html = render(story());
    expect(html).toContain("8 s · 16:9 · preview 640 × 360");
    expect(html).toContain("Render preview");
    // The stage plays the rough cut from the takes (no render needed); it loads the first seconds, then Play is on.
    expect(html).toContain("rough-cut__stage");
    expect(html).toContain("Loading the film: 0 of 2 files");
    expect(html).toContain("Loading the takes to play the film");
    expect(html).not.toContain("Rendered preview"); // the switch shows once a preview exists
    expect(html).toContain("Select a clip on the timeline to edit its sound.");
    // D0290 (STUDIO-13): one play control (the transport's), Render preview secondary, and with nothing selected the
    // monitor takes the inspector's column.
    expect(html).not.toContain("Play film");
    expect(html).not.toContain("primary-button");
    expect(html).toContain("mixer__top mixer__top--wide");
    expect(html).not.toContain("mixer__inspector");
    expect(html).toContain("Open the shot");
    expect(html).toContain("Transitions shorten the film by their length; the ruler shows the real total.");
    expect(html).not.toContain("Export MP4");
    expect(html).toContain("transport");
    // The shell holds the title, Undo, Redo and the Board / Projects links now.
    expect(html).not.toContain("Lighthouse · Mixer");
    expect(html).not.toContain(">Undo<");
  });

  it("tells the user how many shots the preview and export leave out", () => {
    const tl = timeline();
    tl.shots[1].ready = false;
    expect(render(story({ timeline: tl }))).toContain("1 shot has no clip yet. The monitor holds its picture in its place; the rendered preview and the export leave it out.");
  });
});

describe("CaptionsPanel", () => {
  const base = {
    state: { busy: false, notes: [], error: null, file: null }, disabled: false, playheadS: 0, revealLabel: "Reveal",
    onGenerate: noop, onAdd: noop, onEditText: noop, onRemove: noop, onExportSrt: noop, onReveal: noop,
  };

  it("is a closed disclosure with the count, and asks for speech when there is no voice clip", () => {
    const html = renderToStaticMarkup(<CaptionsPanel {...base} project={project()} timeline={timeline()} />);
    expect(html).toContain('<details class="captions-panel">');
    expect(html).not.toContain("open");
    expect(html).toContain("Captions (0)");
    expect(html).toContain("Add speech to the voice lane");
    expect(html).toMatch(/disabled="">Make from voice/);
  });

  it("lists captions with their timeline times and enables Make from voice for a voice clip", () => {
    const voice = clip({ id: "v1", kind: "voice" });
    const p = project({
      audio: [voice],
      captions: [{ id: "c1", clipId: "v1", start: 0.5, end: 2, text: "Hello there" }],
    });
    const tl = timeline();
    tl.audio = [{ id: "v1", start: 3, duration: 5, trim_in: 0, end: 8 }];
    const html = renderToStaticMarkup(<CaptionsPanel {...base} project={p} timeline={tl} />);
    expect(html).toContain("Captions (1)");
    expect(html).toContain('value="Hello there"');
    expect(html).toContain("00:03.5 – 00:05.0");
    expect(html).not.toMatch(/disabled="">Make from voice/);
  });
});
