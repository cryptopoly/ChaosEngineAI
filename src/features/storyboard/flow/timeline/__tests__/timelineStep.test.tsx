/**
 * The Timeline step (WP6): the music card (model picker with Automatic and No music, the words, the take count and
 * its honest time, the takes and the one in the film, the model it needs), the effects, voice and picture-and-sound
 * cards, the Title lane on the timeline, the mixer with the step's cards, and the step's rules.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardProject, StoryboardShot, StoryboardTimeline } from "../../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { MixerTab } from "../../../mixer/MixerTab";
import { Timeline } from "../../../mixer/Timeline";
import { buildLanes } from "../../../mixer/timelineGeometry";
import type { UseStoryboardResult } from "../../../useStoryboard";
import { EffectsCard } from "../EffectsCard";
import { MusicCard, type MusicCardProps } from "../MusicCard";
import { PictureSoundCard } from "../PictureSoundCard";
import { RunTime } from "../RunTime";
import type { MusicTake, ScoreInfo } from "../timelineApi";
import {
  choiceOf,
  clock,
  effectSeconds,
  endTitleSpan,
  endTitleText,
  pickerValue,
  runSeconds,
  startingWords,
  takeOnLane,
} from "../timelineLogic";

const noop = () => undefined;

function shot(id: string, extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id, order: 0, title: id, status: "done", stillPrompt: "", motionPrompt: "", referenceImages: [], startFrom: "generate",
    endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null, speed: 1,
    takes: [{ id: "t", still: null, clip: `media/${id}/t/clip.mp4`, hashes: { clip: "hh" }, settings: {}, measuredSeconds: 4, createdAt: 0, origin: "upload", basis: null }],
    activeTake: "t", transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false, ...extra,
  };
}

function project(extra: Partial<StoryboardProject> = {}): StoryboardProject {
  return {
    schemaVersion: 4, revision: 7, id: "abc", name: "The Gate", createdAt: 0,
    defaults: { width: 1280, height: 720, fps: 24, imageModel: null, videoModel: null, voice: null, exportPreset: "16:9", resolution: "720p" },
    references: { characters: [], places: [] },
    shots: [shot("s1"), shot("s2")],
    audio: [],
    export: { aiLabel: { embedTag: true }, loudnessLufs: -14, captionsSrt: false, captionsBurn: false, stems: false, upscale: "none" },
    captions: [],
    batches: [], undoStack: [], redoStack: [], ...extra,
  } as StoryboardProject;
}

function timeline(): StoryboardTimeline {
  return {
    total: 8,
    shots: [
      { id: "s1", start: 0, end: 4, duration: 4, source_in: 0, source_out: 4, transition_type: "cut", transition_seconds: 0, measured: true, ready: true },
      { id: "s2", start: 4, end: 8, duration: 4, source_in: 0, source_out: 4, transition_type: "cut", transition_seconds: 0, measured: true, ready: true },
    ],
    audio: [],
  } as unknown as StoryboardTimeline;
}

function take(id: string, extra: Partial<MusicTake> = {}): MusicTake {
  return { id, title: "The Gate score", caption: "Low strings", seconds: 18, jobSeconds: 12, model: "m1", modelName: "Score Maker", seed: 1, createdAt: 1, onLane: false, missing: false, ...extra };
}

function info(extra: Partial<ScoreInfo> = {}): ScoreInfo {
  return {
    wanted: true, made: false, seconds: 18, filmSeconds: 8, spareSeconds: 10, caption: "A big orchestral score.",
    model: { id: "m1", name: "Score Maker" }, needed: null, reason: null, choice: null,
    models: [
      { id: "m1", name: "Score Maker", ready: true, reason: null },
      { id: "m2", name: "Big Score", ready: false, reason: "Not downloaded." },
    ],
    takes: [], estimate: { seconds: 40, coldSeconds: 10, basis: "estimated", runs: 0 }, ...extra,
  };
}

function music(extra: Partial<MusicCardProps> = {}) {
  return renderToStaticMarkup(
    <MusicCard projectId="abc" revision={7} info={info()} infoError={null} heldBy={null} disabled={false}
      onChooseModel={noop} onChanged={noop} onOpenUrl={noop} {...extra} />,
  );
}

describe("timeline rules", () => {
  it("adds the model's load once to a run of takes", () => {
    expect(runSeconds({ seconds: 40, coldSeconds: 10, basis: "estimated", runs: 0 }, 1)).toBe(40);
    expect(runSeconds({ seconds: 40, coldSeconds: 10, basis: "estimated", runs: 0 }, 4)).toBe(130);
    expect(runSeconds({ seconds: 12, basis: "measured", runs: 2 }, 2)).toBe(24);
    expect(runSeconds({ seconds: null, basis: "estimated", runs: 0 }, 2)).toBeNull();
    expect(runSeconds(null, 2)).toBeNull();
  });

  it("starts the words from the newest take, else the brief", () => {
    expect(startingWords(info())).toBe("A big orchestral score.");
    expect(startingWords(info({ takes: [take("1", { caption: "Old" }), take("2", { caption: "New" })] }))).toBe("New");
    expect(startingWords(null)).toBe("");
  });

  it("maps Automatic to null and back", () => {
    expect(pickerValue(null)).toBe("");
    expect(pickerValue("none")).toBe("none");
    expect(choiceOf("")).toBeNull();
    expect(choiceOf("m1")).toBe("m1");
  });

  it("finds the take in the film and the end title", () => {
    expect(takeOnLane([take("1"), take("2", { onLane: true })])?.id).toBe("2");
    expect(takeOnLane([take("1")])).toBeNull();
    const p = project({ export: { ...project().export, endCard: true, cardSeconds: 3 } });
    expect(endTitleText(p)).toBe("The Gate");
    expect(endTitleSpan(p, 8)).toEqual({ text: "The Gate", start: 8, seconds: 3 });
    expect(endTitleSpan(project(), 8)).toBeNull();
    expect(endTitleText(project({ export: { ...project().export, endText: "Fin" } }))).toBe("Fin");
  });

  it("formats the playhead and holds an effect inside the model's range", () => {
    expect(clock(65.4)).toBe("1:05");
    expect(effectSeconds(200, { minSeconds: 1, maxSeconds: 11 })).toBe(11);
    expect(effectSeconds(0.2, null)).toBe(1);
    expect(effectSeconds(Number.NaN, null)).toBe(4);
  });
});

describe("RunTime", () => {
  it("says measured or estimated with its basis", () => {
    const measured = renderToStaticMarkup(<RunTime what="2 takes" seconds={95} basis="measured" runs={3} />);
    expect(measured).toContain("2 takes: about");
    expect(measured).toContain("Measured");
    expect(measured).toContain("From 3 runs of this model on this computer.");
    const estimated = renderToStaticMarkup(<RunTime what="One effect" seconds={20} basis="estimated" runs={0} />);
    expect(estimated).toContain("Estimated");
    expect(estimated).toContain("not yet timed on this computer");
    expect(renderToStaticMarkup(<RunTime what="1 take" seconds={null} basis="estimated" runs={0} />)).toContain("no time known");
  });
});

describe("MusicCard", () => {
  it("offers Automatic with the model, each model, and No music", () => {
    const html = music();
    expect(html).toContain("Automatic (Score Maker)");
    expect(html).toContain("Big Score (not ready)");
    expect(html).toContain("No music");
    expect(html).toContain("Write it from the brief");
    expect(html).toContain("18 s: the film&#x27;s 8 s and 10 s more, faded out at the end");
    expect(html).toContain("Make 2 takes");
    expect(html).toContain("2 takes: about");
    expect(html).toContain("Estimated");
  });

  it("lists the takes, marks the one in the film, and offers to take it out", () => {
    const html = music({ info: info({ takes: [take("1"), take("2", { onLane: true })] }) });
    expect(html).toContain("Take 1");
    expect(html).toContain("Take 2");
    expect(html).toContain("In the film");
    expect(html).toContain("Use this");
    expect(html).toContain("Make 2 more takes");
    expect(html).toContain("Take the music out of the film");
    expect(html).toContain('aria-pressed="true"');
  });

  it("names the model the film needs when none can run", () => {
    const html = music({ info: info({ model: null, needed: { id: "m2", name: "Big Score", installed: false }, reason: "Not downloaded.", estimate: null }) });
    // One sentence, the reason not nested in it (review m12).
    expect(html).toContain("No music model is installed yet. Get Big Score under Music &gt; Models.");
    expect(html).not.toContain("Not downloaded.");
    expect(html).not.toContain("about");
  });

  it("with no model the film needs, gives the reason as its own sentence", () => {
    const html = music({ info: info({ model: null, needed: null, reason: "The music pack is not installed.", estimate: null }) });
    expect(html).toContain("No music model can run here. The music pack is not installed.");
  });

  it("says the film has no music when it is set to none", () => {
    const html = music({ info: info({ choice: "none", model: null }) });
    expect(html).toContain("No music in this film.");
    expect(html).not.toContain("Write it from the brief");
  });

  it("shows the licence line of a model that asks for it", () => {
    const html = music({ info: info({ models: [{ id: "m1", name: "Score Maker", ready: true, reason: null, attribution: "ACE Music", attributionUrl: "https://acemusic.ai" }] }) });
    expect(html).toContain("ACE Music");
  });

  it("says that ACE Music's estimated time comes from one fast Mac, on Macs only", () => {
    const row = { id: "m1", name: "Score Maker", ready: true, reason: null };
    const says = (attribution: string | null, estimate: Record<string, unknown>) =>
      music({ info: info({ models: [{ ...row, attribution }], estimate: { seconds: 40, basis: "estimated", runs: 0, lane: "mlx", ...estimate } as ScoreInfo["estimate"] }) })
        .includes("The makers of ACE Music timed this on an M5 Max.");
    expect(says("ACE Music", {})).toBe(true);
    expect(says("ACE Music", { lane: "cuda" })).toBe(false);
    expect(says("ACE Music", { basis: "measured", runs: 2 })).toBe(false);
    expect(says(null, {})).toBe(false);
  });

  it("keeps the buttons off while the lead holds the project", () => {
    const html = music({ heldBy: "The lead is making the clips." });
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*title="The lead is making the clips."/);
  });
});

describe("the other cards", () => {
  it("effects: model picker and the playhead", () => {
    const html = renderToStaticMarkup(
      <EffectsCard projectId="abc" revision={7} playheadS={65} heldBy={null} disabled={false} onChooseModel={noop} onChanged={noop} />,
    );
    expect(html).toContain("Effects");
    expect(html).toContain("Describe a sound");
    expect(html).toContain("Make it at 1:05");
    expect(html).toContain("No effects");
  });


  it("picture and sound: clip sound and the end title", () => {
    const off = renderToStaticMarkup(<PictureSoundCard story={{} as never} project={project()} disabled={false} onClipSound={noop} onEndTitle={noop} />);
    expect(off).toContain("The clips keep their own sound");
    expect(off).toContain("Show the title at the end");
    expect(off).not.toContain("Shown for");
    const on = renderToStaticMarkup(
      <PictureSoundCard story={{} as never} project={project({ export: { ...project().export, endCard: true, cardSeconds: 3 } })} disabled={false} onClipSound={noop} onEndTitle={noop} />,
    );
    expect(on).toContain("Shown for 3 s after the last shot");
    expect(on).toContain('placeholder="The Gate"');
  });
});

describe("the lanes and the step on the mixer", () => {
  it("draws the Title lane with the end title after the last shot", () => {
    const p = project();
    const lanes = buildLanes(p, timeline(), "Shot {n}");
    const labels = { picture: "Clips", native: "Clip sound", voice: "Voice", sfx: "Effects", music: "Music" };
    const base = { projectId: "abc", durationS: 8, pxPerSecond: 10, playheadS: 0, lanes, laneLabels: labels, selectedId: null, selectedType: null,
      onSelect: noop, onCommit: noop, onRelink: noop, onKeyDown: noop, onAdd: noop, onSeek: noop, onClearSelection: noop } as const;
    const withCard = renderToStaticMarkup(<Timeline {...base} titleLane={{ label: "Title", emptyText: "No title.", card: { text: "The Gate", start: 8, seconds: 2 } }} />);
    expect(withCard).toContain("timeline__lane--title");
    expect(withCard).toContain("Title, The Gate, from 8 to 10 seconds");
    const empty = renderToStaticMarkup(<Timeline {...base} titleLane={{ label: "Title", emptyText: "No title.", card: null }} />);
    expect(empty).toContain("No title.");
    expect(renderToStaticMarkup(<Timeline {...base} />)).not.toContain("timeline__lane--title");
  });

  it("hatches and labels a shot with no clip yet, which holds its picture (design review m16)", () => {
    const still = { id: "t", still: "media/s2/t/still.png", clip: null, hashes: { still: "hs" }, settings: {}, measuredSeconds: null, createdAt: 0, origin: "batch", basis: null };
    const p = project({ shots: [shot("s1"), shot("s2", { takes: [still as never] })] });
    const lanes = buildLanes(p, timeline(), "Shot {n}");
    const html = renderToStaticMarkup(
      <Timeline projectId="abc" durationS={8} pxPerSecond={10} playheadS={0} lanes={lanes} laneLabels={{ picture: "Clips", native: "Clip sound", voice: "Voice", sfx: "Effects", music: "Music" }} selectedId={null} selectedType={null}
        onSelect={noop} onCommit={noop} onRelink={noop} onKeyDown={noop} onAdd={noop} onSeek={noop} onClearSelection={noop} />,
    );
    expect(html.match(/timeline__clip--held/g)).toHaveLength(1);
    expect(html).toMatch(/data-clip-id="s2"[^]*?class="timeline__held">No clip</);
  });

  it("puts the step's cards under the lanes with the playhead", () => {
    const story = { busy: false, op: async () => true, opFrom: async () => true, reload: async () => undefined, undo: async () => undefined, redo: async () => undefined } as unknown as UseStoryboardResult;
    const seen: number[] = [];
    const html = renderToStaticMarkup(
      <MixerTab story={story} project={project()} timeline={timeline()} onOpenShot={noop}
        render={{ job: null, starting: false, error: null, needsVideoTools: false, previewVersion: 0, hasPreview: false, startedAt: null, start: async () => true, cancel: async () => undefined, clearError: noop } as never}
        flow={{
          laneLabels: { picture: "Clips" },
          titleLane: { label: "Title", emptyText: "No title.", card: null },
          below: (ctx) => {
            seen.push(ctx.playheadS);
            return <p>Cards under the lanes</p>;
          },
        }} />,
    );
    expect(html).toContain("Cards under the lanes");
    expect(html).toContain("timeline__lane--title");
    expect(html).toContain(">Clips<");
    expect(seen).toEqual([0]);
  });
});
