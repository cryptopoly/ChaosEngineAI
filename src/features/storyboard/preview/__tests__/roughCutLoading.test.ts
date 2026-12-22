/**
 * What the rough cut loads and when (PF-9): the seconds at the playhead first, then a window ahead of it; play waits
 * where the next files are not here, and a sound that arrives during play is heard at its place. Mounted without a DOM,
 * with a stand-in audio clock and file server.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const server = vi.hoisted(() => ({ asked: [] as string[], open: new Map<string, (ok: boolean) => void>(), held: false }));
vi.mock("../../../../api", () => ({
  apiFetch: (url: string) => {
    const rel = decodeURIComponent(url.split("path=")[1]);
    server.asked.push(rel);
    const answer = (ok: boolean) => ({ ok, status: ok ? 200 : 404, blob: async () => ({ rel, arrayBuffer: async () => rel }) });
    if (!server.held) return Promise.resolve(answer(true));
    return new Promise((resolve) => server.open.set(rel, (ok) => resolve(answer(ok))));
  },
}));

import { mountHook } from "../../__tests__/hookRunner";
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
  Object.assign(server, { asked: [], held: false });
  server.open.clear();
  Object.assign(audio, { now: 0, sources: [] });
  vi.stubGlobal("AudioContext", FakeContext);
  vi.stubGlobal("requestAnimationFrame", (next: () => void) => ((step = next), 1));
  vi.stubGlobal("cancelAnimationFrame", () => undefined);
  vi.stubGlobal("setInterval", () => 0);
  vi.stubGlobal("URL", { createObjectURL: (blob: { rel: string }) => `blob:${blob.rel}`, revokeObjectURL: vi.fn() });
});
afterEach(() => vi.unstubAllGlobals());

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
    vi.spyOn(performance, "now").mockImplementation(() => audio.now * 1000 + 1000);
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
    vi.restoreAllMocks();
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
