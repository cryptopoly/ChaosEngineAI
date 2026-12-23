/**
 * What the rough cut loads and when (PF-9): the seconds at the playhead first, then a window ahead of it; play waits
 * where the next files are not here, and a sound that arrives during play is heard at its place. Mounted without a DOM,
 * with a stand-in audio clock and file server.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, options: { defaultValue?: string } = {}) => options.defaultValue ?? "" }) }));
vi.mock("../../../../hooks/useDialogFocus", () => ({ useDialogFocus: () => undefined }));
type Trouble = "down" | 404 | 503;
const server = vi.hoisted(() => ({ asked: [] as string[], open: new Map<string, (ok: boolean | 503) => void>(), held: false, trouble: null as Trouble | null, broken: "" }));
vi.mock("../../../../api", () => ({
  apiFetch: (url: string) => {
    const rel = decodeURIComponent(url.split("path=")[1]);
    server.asked.push(rel);
    const answer = (status: number) => ({ ok: status === 200, status, blob: async () => ({ rel, arrayBuffer: async () => rel }) });
    if (server.trouble === "down") return Promise.reject(new TypeError("Failed to fetch"));
    if (!server.held) return Promise.resolve(answer(rel === server.broken ? 503 : server.trouble ?? 200));
    return new Promise((resolve) => server.open.set(rel, (ok) => resolve(answer(ok === true ? 200 : ok || 404))));
  },
}));

import type { StoryboardProject, StoryboardTimeline } from "../../../../types";
import { mountHook } from "../../__tests__/hookRunner";
import { useMixerRoughCut } from "../../mixer/useMixerRoughCut";
import { shot, take } from "../../variations/__tests__/fixtures";
import { RoughCutPlayer } from "../RoughCutPlayer";
import type { CutPiece, CutSound, RoughCut } from "../roughCutLogic";
import { useRoughCut, type RoughCutHooks } from "../useRoughCut";

interface Source { path: string; at: number; offset: number; stopped: boolean }
const audio = { now: 0, sources: [] as Source[] };
const param = () => ({ value: 1, setValueAtTime: vi.fn(), linearRampToValueAtTime: vi.fn(), setTargetAtTime: vi.fn() });
class FakeContext {
  state = "running";
  destination = {};
  get currentTime() { return audio.now; }
  createGain() { return { gain: param(), connect: vi.fn() }; }
  createBufferSource() {
    const made: Source & { buffer: { path: string } } = { path: "", at: 0, offset: 0, stopped: false, buffer: { path: "" } };
    return Object.assign(made, {
      playbackRate: param(), connect: vi.fn(), disconnect: vi.fn(),
      start(at: number, offset: number) { Object.assign(made, { path: made.buffer.path, at, offset }); audio.sources.push(made); },
      stop() { made.stopped = true; },
    });
  }
  decodeAudioData = async (path: string) => ({ path, duration: 600 });
  resume = async () => undefined;
  close = async () => undefined;
}

let step: () => void = () => undefined;
const flush = async () => { for (let i = 0; i < 200; i++) await Promise.resolve(); };
const playing = () => audio.sources.filter((s) => !s.stopped).map((s) => s.path);

/** `count` shots of `seconds` each, with their own sound, and a song under them all. */
function film(count: number, seconds = 2): RoughCut {
  const pieces: CutPiece[] = Array.from({ length: count }, (_, i) => ({
    shotId: `s${i}`, index: i, title: "", start: i * seconds, end: (i + 1) * seconds, duration: seconds, sourceIn: 0, speed: 1, fadeIn: 0,
    media: { kind: "clip", clip: `clip${i}`, still: null }, draft: false, quality: null,
  }));
  const sound = (id: string, start: number, duration: number, kind: CutSound["kind"]): CutSound =>
    ({ id, kind, path: id, start, duration, offset: 0, rate: 1, gain: 1, fadeIn: 0, fadeOut: 0, duck: false, loop: false });
  return {
    total: count * seconds, pieces, sounds: [...pieces.map((p) => sound((p.media as { clip: string }).clip, p.start, seconds, "native")), sound("song", 0, count * seconds, "music")],
    captions: [], missing: 0, drafts: 0, brand: null, lead: 0, shotsEnd: count * seconds,
  };
}

const mount = (cut: RoughCut, hooks: RoughCutHooks = { aheadS: 20 }) => mountHook(() => useRoughCut("p", cut, hooks));

beforeEach(() => {
  Object.assign(server, { asked: [], held: false, trouble: null, broken: "" });
  server.open.clear();
  Object.assign(audio, { now: 0, sources: [] });
  vi.stubGlobal("AudioContext", FakeContext);
  vi.stubGlobal("requestAnimationFrame", (next: () => void) => ((step = next), 1));
  vi.stubGlobal("cancelAnimationFrame", () => undefined);
  vi.stubGlobal("setInterval", () => 0);
  vi.stubGlobal("URL", { createObjectURL: (blob: { rel: string }) => `blob:${blob.rel}`, revokeObjectURL: vi.fn() });
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});
/** The page's clock runs with the audio clock. */
const oneClock = () => vi.spyOn(performance, "now").mockImplementation(() => audio.now * 1000 + 1000);

describe("what is loaded", () => {
  it("opening a long film reads the first seconds, not every clip", async () => {
    const player = mount(film(120));
    expect(player.now.ready).toBe(false);
    await flush();
    expect(player.now.ready).toBe(true);
    // 20 s of 2 s shots (the one that starts at 20 s with them) and the song.
    expect(server.asked).toEqual(["song", ...Array.from({ length: 11 }, (_, i) => `clip${i}`)]);
    expect(player.now.urlOf("clip10")).toBe("blob:clip10");
    expect(player.now.urlOf("clip11")).toBeNull();
    player.unmount();
  });

  it("a jump loads from there, soonest first, and nothing twice", async () => {
    const player = mount(film(120));
    await flush();
    server.asked = [];
    player.now.seek(100.5);
    await flush();
    expect(server.asked).toEqual(Array.from({ length: 11 }, (_, i) => `clip${i + 50}`));
    player.now.seek(1);
    await flush();
    expect(server.asked).toHaveLength(11);
    player.unmount();
  });

  it("play keeps the window ahead of the playhead", async () => {
    oneClock();
    const player = mount(film(120));
    await flush();
    player.now.play();
    for (audio.now = 0; audio.now < 30; audio.now += 0.5) {
      step();
      await flush();
    }
    expect(player.now.waiting).toBe(false);
    expect(player.now.timeS).toBeGreaterThan(29);
    expect(server.asked).toContain("clip24"); // starts at 48 s
    expect(server.asked).not.toContain("clip26");
    player.unmount();
  });

  const names = Array.from({ length: 120 }, (_, i) => `n${i}`);
  const project = {
    id: "p", name: "Film", defaults: { width: 1280, height: 720, fps: 24, exportPreset: "16:9" }, audio: [], captions: [],
    references: { characters: [], places: [] }, export: {}, shots: names.map((n) => shot([take(`t-${n}`, 1, n, n)], { id: n, title: n })),
  } as unknown as StoryboardProject;
  const timeline: StoryboardTimeline = {
    total: 240, audio: [], problems: [],
    shots: names.map((id, i) => ({ id, start: i * 2, end: i * 2 + 2, duration: 2, source_in: 0, source_out: 2, transition_type: "cut", transition_seconds: 0, measured: true, ready: true })),
  };
  it.each([
    ["the Timeline", () => useMixerRoughCut(project, timeline, { current: false })],
    ["the film's own player", () => RoughCutPlayer({ project, timeline, onClose: () => undefined })],
  ] as Array<[string, () => unknown]>)("%s opens with a window of the film", async (_name, screen) => {
    const opened = mountHook(screen);
    await flush();
    expect(server.asked).toHaveLength(11);
    opened.unmount();
  });

  it("without a window (the Editor) the whole film is read, the start of it first", async () => {
    const player = mount(film(30), {});
    await flush();
    expect(new Set(server.asked).size).toBe(31);
    expect(server.asked.slice(0, 3)).toEqual(["song", "clip0", "clip1"]);
    player.unmount();
  });

  it("a file that cannot be read is named, and the film plays without it", async () => {
    server.held = true;
    const player = mount(film(3));
    for (let i = 0; i < 4; i++) {
      server.open.forEach((answer, rel) => answer(rel !== "clip1"));
      await flush();
    }
    expect(player.now.load.failed).toEqual(["clip1"]);
    expect(player.now.ready).toBe(true);
    player.now.play();
    expect(playing()).toEqual(["clip0", "clip2", "song"]);
    player.unmount();
  });
});

describe("playing while files arrive", () => {
  const answer = async (...rels: string[]) => {
    for (const rel of rels) server.open.get(rel)!(true);
    await flush();
  };

  it("a jump to a part that is not here holds the clock until its next seconds are, then goes on from there", async () => {
    const player = mount(film(120));
    await flush();
    player.now.play();
    audio.now = 1;
    server.held = true;
    player.now.seek(100.5);
    await flush();
    expect(player.now).toMatchObject({ playing: true, waiting: true, timeS: 100.5, load: { done: 1, total: 3 } });
    expect(playing()).toEqual([]);
    audio.now = 5;
    expect(player.now.now()).toBe(100.5);
    await answer("clip50");
    expect(player.now.waiting).toBe(true);
    await answer("clip51");
    expect(player.now.waiting).toBe(false);
    expect(playing()).toEqual(["clip50", "clip51", "song"]);
    audio.now = 6;
    expect(player.now.now()).toBeCloseTo(101.44, 5); // 1 s later, less the 60 ms of lead
    player.unmount();
  });

  it("a sound that arrives during play is heard at its place, once", async () => {
    server.held = true;
    const player = mount(film(6));
    await answer("song", "clip0", "clip1");
    player.now.play();
    expect(playing()).toEqual(["clip0", "clip1", "song"]);
    audio.now = 1;
    await answer("clip2");
    const late = audio.sources.filter((s) => s.path === "clip2");
    expect(late).toHaveLength(1);
    expect(late[0].at).toBeCloseTo(4.06, 5); // play began at 0.06 on the audio clock, its shot is at 4 s
    player.unmount();
  });

  it("stops where the files did not keep up, and Pause ends the wait", async () => {
    server.held = true;
    const player = mount(film(6));
    await answer("song", "clip0", "clip1");
    player.now.play();
    audio.now = 4.2; // the third shot starts at 4 s and is not here
    step();
    await flush();
    expect(player.now).toMatchObject({ playing: true, waiting: true });
    expect(playing()).toEqual([]);
    player.now.toggle();
    await flush();
    expect(player.now.playing).toBe(false);
    await answer("clip2", "clip3", "clip4");
    expect(player.now.waiting).toBe(false);
    expect(playing()).toEqual([]); // paused: nothing starts by itself
    player.unmount();
  });
});

describe("the loading screen", () => {
  const answer = async (...rels: string[]) => {
    for (const rel of rels) server.open.get(rel)!(true);
    await flush();
  };

  it("stays off a film that plays while its next files are still on their way", async () => {
    server.held = true;
    const player = mount(film(8));
    await answer("song", "clip0", "clip1");
    player.now.play();
    audio.now = 1.5;
    step(); // the third shot, at 4 s, is now among the next seconds and is not here
    await answer("clip3");
    expect(player.now).toMatchObject({ playing: true, waiting: false, load: { done: 3, total: 4 } });
    audio.now = 4.2;
    step();
    await flush();
    expect(player.now.waiting).toBe(true);
    player.unmount();
  });

  it("goes from a paused film once the picture at the playhead is here", async () => {
    server.held = true;
    const player = mount(film(8));
    await answer("song", "clip0", "clip1");
    player.now.seek(8.6);
    await answer("clip2", "clip3");
    expect(player.now.waiting).toBe(true);
    await answer("clip4");
    expect(player.now).toMatchObject({ waiting: false, load: { done: 2, total: 3 } });
    player.unmount();
  });

  it("goes at Pause when only the seconds after the playhead were waited for", async () => {
    server.held = true;
    const player = mount(film(8));
    await answer("song", "clip0", "clip1");
    player.now.play();
    player.now.seek(8.6);
    await answer("clip4");
    expect(player.now).toMatchObject({ playing: true, waiting: true });
    player.now.pause();
    await flush();
    expect(player.now).toMatchObject({ playing: false, waiting: false });
    player.unmount();
  });
});

describe("a file that did not come", () => {
  it.each([["down", 8, 0], [503, 8, 0], [404, 4, 4]] as Array<[Trouble, number, number]>)(
    "%s: the next seek asks again only when it may still come", async (trouble, asked, failed) => {
      oneClock();
      server.trouble = trouble;
      const player = mount(film(3));
      await flush();
      expect(player.now.ready).toBe(true);
      expect(player.now.load.failed).toHaveLength(4);
      server.trouble = null;
      audio.now = 2;
      player.now.seek(0.5);
      await flush();
      expect(server.asked).toHaveLength(asked);
      expect(player.now.load.failed).toHaveLength(failed);
      player.unmount();
    });

  it("Play asks again too and waits for the answer; the file stays named until it is read", async () => {
    oneClock();
    server.trouble = "down";
    const player = mount(film(3));
    await flush();
    Object.assign(server, { trouble: null, held: true });
    audio.now = 2;
    player.now.play();
    await flush();
    expect(player.now).toMatchObject({ playing: true, waiting: true });
    expect(player.now.load.failed).toHaveLength(4);
    for (const rel of ["song", "clip0", "clip1"]) server.open.get(rel)!(true);
    await flush();
    expect(player.now.waiting).toBe(false);
    expect(player.now.load.failed).toEqual(["clip2"]);
    expect(server.asked.slice(-1)).toEqual(["clip2"]); // the others came, so it may too
    expect(playing()).toEqual(["clip0", "clip1", "song"]);
    player.unmount();
  });

  it("a film that plays asks again by itself after a pause, goes on meanwhile, and the sound joins at its place", async () => {
    oneClock();
    server.trouble = 503;
    const player = mount(film(4, 10));
    await flush();
    expect(server.asked).toHaveLength(4);
    player.now.play();
    const playTo = async (end: number) => {
      for (; audio.now < end; audio.now += 0.5) {
        step();
        await flush();
      }
    };
    await playTo(4.5);
    expect(server.asked).toHaveLength(4);
    await playTo(9.5);
    expect(server.asked).toHaveLength(7); // one round of three, not one for each step
    Object.assign(server, { trouble: null, held: true });
    await playTo(12.5);
    expect(server.asked).toHaveLength(10);
    expect(player.now).toMatchObject({ playing: true, waiting: false });
    expect(player.now.timeS).toBeGreaterThan(11.5);
    expect(playing()).toEqual([]);
    server.open.get("song")!(true);
    await flush();
    expect(playing()).toEqual(["song"]);
    expect(audio.sources[0].at - audio.sources[0].offset).toBeCloseTo(0.06, 5); // as if it had played from the start
    player.unmount();
  });

  it("a clip that keeps failing is asked for once while the rest of a paused film loads", async () => {
    server.broken = "clip3";
    const player = mount(film(40), {});
    await flush();
    expect(player.now.urlOf("clip39")).toBe("blob:clip39");
    expect(player.now.load.failed).toEqual(["clip3"]);
    expect(server.asked.filter((rel) => rel === "clip3")).toHaveLength(1);
    player.unmount();
  });

  it("clips that keep failing do not hold back the ones that were not asked for yet", async () => {
    oneClock();
    server.held = true;
    const player = mount(film(10), {});
    const answer = async (ok: true | 503, ...rels: string[]) => {
      for (const rel of rels) server.open.get(rel)!(ok);
      await flush();
    };
    await answer(true, "song", "clip0", "clip1");
    await answer(true, "clip2");
    await answer(503, "clip3", "clip4", "clip5");
    audio.now = 6; // the pause is over
    await answer(true, "clip6", "clip7", "clip8");
    expect(server.asked.slice(-3)).toEqual(["clip9", "clip3", "clip4"]);
    player.unmount();
  });

  it("a seek too soon after the last loss asks once the second is over, and only once", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    oneClock();
    server.trouble = "down";
    const player = mount(film(3));
    await flush();
    expect(server.asked).toHaveLength(4);
    audio.now = 0.3;
    player.now.seek(0.5);
    player.now.seek(0.6);
    await flush();
    expect(server.asked).toHaveLength(4);
    audio.now = 1;
    await vi.advanceTimersByTimeAsync(700);
    await flush();
    expect(server.asked).toHaveLength(7); // the song and the two clips of the next seconds, still down
    server.trouble = null;
    audio.now = 60;
    await vi.advanceTimersByTimeAsync(59_000);
    await flush();
    expect(server.asked).toHaveLength(7); // nobody pressed since
    player.unmount();
  });

  it("dragging the playhead through an outage asks for the files there about once a second, not at every move", async () => {
    oneClock();
    server.trouble = "down";
    const player = mount(film(120));
    await flush();
    for (let i = 0; i < 300; i++) {
      audio.now = i / 100;
      player.now.seek(10 + i / 100);
      await flush();
    }
    const again = server.asked.length - new Set(server.asked).size;
    expect(again).toBeGreaterThan(0);
    expect(again).toBeLessThanOrEqual(3 * 4); // three seconds; the song and up to three clips are among the next seconds
    player.unmount();
  });

  it("the ones behind the playhead come too, once the first file is read again", async () => {
    oneClock();
    server.trouble = "down";
    const player = mount(film(8));
    await flush();
    player.now.seek(14.5);
    server.trouble = null;
    audio.now = 2;
    player.now.seek(15);
    await flush();
    expect(player.now.load.failed).toEqual([]);
    expect(player.now.urlOf("clip0")).toBe("blob:clip0");
    player.unmount();
  });
});

describe("the picture of a paused film", () => {
  it("ends on the newest of quick steps, not on the first", () => {
    class Video {
      style = {};
      paused = true;
      seeking = false;
      duration = 2;
      onseeked: (() => void) | null = null;
      private at = 0;
      get currentTime() { return this.at; }
      set currentTime(t: number) { Object.assign(this, { at: t, seeking: true }); }
      arrive() { this.seeking = false; this.onseeked?.(); }
    }
    vi.stubGlobal("HTMLVideoElement", Video);
    const player = mount(film(3));
    const el = new Video();
    player.now.registerLayer("s0", el as unknown as HTMLElement);
    for (const t of [0.5, 0.54, 0.58]) player.now.seek(t);
    expect(el.currentTime).toBe(0.5);
    el.arrive();
    expect(el.currentTime).toBe(0.58);
    el.arrive();
    expect(el.seeking).toBe(false);
    player.unmount();
  });
});
