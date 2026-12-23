import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { StoryboardProject, StoryboardShot } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { CaptionsPanel } from "../mixer/CaptionsPanel";
import { PlanShotRow } from "../PlanShotRow";
import { SongRuler } from "../song/SongRuler";
import { createUnsavedTextStore, trackSave, UnsavedTextContext, type UnsavedTextStore } from "../unsavedText";
import { UnsavedTextNotice, useUnsavedText } from "../useUnsavedText";
import { mountHook } from "./hookRunner";
import { forgetKept } from "../keptText";
import type { UseStoryboardResult } from "../useStoryboard";

const noop = () => undefined;
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

function shot(id: string, extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id, order: 0, title: "Steam", status: "idle", stillPrompt: "A teapot", motionPrompt: "", referenceImages: [],
    startFrom: "generate", endImage: null, seconds: 4, seed: null, locked: false, trimIn: 0, trimOut: null,
    speed: 1, takes: [], activeTake: null, transition: { type: "cut", seconds: 0 }, nativeSoundDb: 0, redo: false,
    ...extra,
  };
}

function project(extra: Partial<StoryboardProject> = {}): StoryboardProject {
  return {
    schemaVersion: 3, revision: 4, id: "0123456789abcdef", name: "Tea shop", createdAt: 0,
    defaults: { width: 1280, height: 720, fps: 24, imageModel: null, videoModel: null, voice: null, exportPreset: "16:9", resolution: "720p" },
    references: { characters: [], places: [], styles: [] }, shots: [], audio: [],
    export: { aiLabel: { embedTag: true }, loudnessLufs: -16, captionsSrt: false, captionsBurn: false, stems: false, upscale: "none" },
    captions: [], batches: [], undoStack: [], redoStack: [], ...extra,
  } as StoryboardProject;
}

function story(p: StoryboardProject): UseStoryboardResult {
  return {
    projectId: p.id, project: p, timeline: null, loading: false, error: null, notFound: false, notice: null,
    dismissNotice: noop, busy: false, batch: null, reload: async () => undefined, op: vi.fn(async () => true),
    opFrom: vi.fn(async () => true), undo: async () => undefined, redo: async () => undefined,
    startBatch: async () => true, cancelBatch: async () => undefined,
  } as unknown as UseStoryboardResult;
}

function within(store: UnsavedTextStore, node: React.ReactNode) {
  return renderToStaticMarkup(<UnsavedTextContext.Provider value={store}>{node}</UnsavedTextContext.Provider>);
}

describe("unsaved text store (S-O)", () => {
  it("keeps a refused save with its reason and clears it when a later save lands", async () => {
    const store = createUnsavedTextStore();
    const seen: number[] = [];
    store.subscribe(() => seen.push(1));

    store.lastFailure = "conflict";
    trackSave(store, "plan:brief", "My words", Promise.resolve(false));
    await flush();
    expect(store.get("plan:brief")).toEqual({ text: "My words", kind: "conflict" });

    store.lastFailure = "failed";
    trackSave(store, "plan:brief", "My words", Promise.resolve(false));
    await flush();
    expect(store.get("plan:brief")).toEqual({ text: "My words", kind: "failed" });

    trackSave(store, "plan:brief", "My words", Promise.resolve(true));
    await flush();
    expect(store.get("plan:brief")).toBeNull();
    expect(seen.length).toBe(6); // each save on its way, and its end
  });

  it("takes a rejected save as not answered, and a caller without a promise as saved", async () => {
    const store = createUnsavedTextStore();
    trackSave(store, "k", "typed", Promise.reject(new Error("offline")));
    await flush();
    expect(store.get("k")).toEqual({ text: "typed", kind: "failed" });
    trackSave(store, "k", "typed", undefined);
    expect(store.get("k")).toBeNull();
  });

  it("keeps each field apart", async () => {
    const store = createUnsavedTextStore();
    store.lastFailure = "conflict";
    trackSave(store, "a", "one", Promise.resolve(false));
    trackSave(store, "b", "two", Promise.resolve(true));
    await flush();
    expect(store.get("a")?.text).toBe("one");
    expect(store.get("b")).toBeNull();
  });
});

describe("a reload", () => {
  let storage: Map<string, string>;
  let page: EventTarget;
  beforeEach(() => {
    storage = new Map();
    page = new EventTarget();
    vi.stubGlobal("window", page);
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => storage.get(key) ?? null, setItem: (key: string, text: string) => storage.set(key, text),
      removeItem: (key: string) => storage.delete(key),
    });
  });
  afterEach(() => vi.unstubAllGlobals());

  const field = (store: UnsavedTextStore, saved: string, text = saved) => mountHook(() =>
    useUnsavedText("card:s1:title", { text, saved, dirty: text !== saved, send: () => Promise.resolve(true), restore: noop, store }));

  it("keeps what was typed and not saved, per project, until it is saved or given up", () => {
    field(createUnsavedTextStore("p1"), "Door", "The red door");
    page.dispatchEvent(new Event("pagehide"));
    expect(field(createUnsavedTextStore("p2"), "Door").now.entry).toBeNull(); // another film's
    const after = field(createUnsavedTextStore("p1"), "Door");
    expect(after.now.entry).toEqual({ text: "The red door", kind: "left", base: "Door" });
    expect(renderToStaticMarkup(after.now.notice as never)).toContain("The page closed before it was saved.");

    // It was on its way and arrived after all: nothing to put back.
    expect(field(createUnsavedTextStore("p1"), "The red door").now.entry).toBeNull();
    expect(storage.size).toBe(0);
  });

  it("keeps a save that is still on its way, whoever sent it", async () => {
    const store = createUnsavedTextStore("p1");
    let land: (ok: boolean) => void = noop;
    trackSave(store, "card:s1:title", "The red door", new Promise((resolve) => { land = resolve; }), "Door");
    expect(field(store, "Door").now.entry).toBeNull(); // nothing to say yet
    expect(field(createUnsavedTextStore("p1"), "Door").now.entry).toMatchObject({ text: "The red door", kind: "left" });
    land(true);
    await flush();
    expect(storage.size).toBe(0);
  });

  it("says that the text has changed since, and shows both", () => {
    field(createUnsavedTextStore("p1"), "Door", "The red door");
    page.dispatchEvent(new Event("pagehide"));
    const after = field(createUnsavedTextStore("p1"), "The blue door");
    expect(after.now.entry).toMatchObject({ text: "The red door", kind: "changed" });
    const html = renderToStaticMarkup(after.now.notice as never);
    expect(html).not.toContain("did not answer");
    expect(html).toMatch(/has changed since.*Now<.*The blue door.*Yours, not saved<.*The red door/);
    expect(html).toContain(">Put it back</button>");
    expect(html).toContain(">Keep the latest</button>");
  });

  it("two windows of a project keep their own words", () => {
    const [one, two] = [createUnsavedTextStore("p1"), createUnsavedTextStore("p1")];
    one.set("a", { text: "one", kind: "left" });
    two.set("b", { text: "two", kind: "left" });
    const after = createUnsavedTextStore("p1");
    expect([after.get("a")?.text, after.get("b")?.text]).toEqual(["one", "two"]);
    forgetKept("p1");
    expect(storage.size).toBe(0);
  });
});

describe("Your text was not saved", () => {
  it("offers Put it back after a conflict and Retry when the backend did not answer, with the text", () => {
    const conflict = renderToStaticMarkup(<UnsavedTextNotice entry={{ text: "A calm tea shop", kind: "conflict" }} onPutBack={noop} onDismiss={noop} />);
    expect(conflict).toContain("Your text was not saved");
    expect(conflict).toContain("It changed elsewhere first; the field shows the latest.");
    expect(conflict).toContain("A calm tea shop");
    expect(conflict).toContain(">Put it back</button>");
    expect(conflict).toContain(">Keep the latest</button>");
    const failed = renderToStaticMarkup(<UnsavedTextNotice entry={{ text: "Line one", kind: "failed" }} onPutBack={noop} onDismiss={noop} />);
    expect(failed).toContain("The backend did not answer.");
    expect(failed).toContain(">Retry</button>");
    expect(failed).toContain(">Discard my text</button>");
    expect(failed).not.toContain("Put it back");
    const refused = (reason: string) => renderToStaticMarkup(<UnsavedTextNotice entry={{ text: "x", kind: "failed", reason }} onPutBack={noop} onDismiss={noop} />);
    expect(refused("edit_reference: description: String should have at most 4000 characters")).toContain("It is too long: at most 4,000 characters fit.");
    expect(refused("set_lines: lines: List should have at most 6 items after validation, not 7")).toContain("There are already 6 here, the most there can be.");
    expect(refused("The disk is full.")).toContain("The disk is full.");
    expect(refused("The disk is full.")).not.toContain("did not answer");
  });

  it("shows under the shot row's fields, a cast card, a caption and a section label when the project kept text", () => {
    const store = createUnsavedTextStore();
    const p = project({ shots: [shot("s1")] });
    store.set("plan:brief", { text: "My own brief", kind: "conflict" });
    store.set("plan:s1:stillPrompt", { text: "My picture prompt", kind: "failed" });
    store.set("caption:cap1", { text: "Hello there", kind: "failed" });
    store.set("song:section:1", { text: "Chorus", kind: "conflict" });

    const row = within(store, <PlanShotRow story={story(p)} projectId={p.id} shot={p.shots[0]} number={1} canAsk={false} onModelMissing={noop} />);
    expect(row).toContain("My picture prompt");
    expect(row).toContain(">Retry</button>");


    const ruler = within(store, (
      <SongRuler seconds={60} sections={[{ start: 0, end: 30, label: "A", energy: 0.4 }, { start: 30, end: 60, label: "B", energy: 0.8 }] as never} onRename={() => Promise.resolve(true)} />
    ));
    expect(ruler).toContain("Chorus");

    const timeline = { duration: 4, shots: [], audio: [], captions: [{ id: "cap1", text: "Hi", start: 0, end: 2 }] };
    const captions = within(store, (
      <CaptionsPanel
        project={project({ captions: [{ id: "cap1", text: "Hi", start: 0, end: 2 }] } as never)}
        timeline={timeline as never}
        state={{ busy: false, notes: [], error: null, file: null }}
        disabled={false}
        playheadS={0}
        revealLabel="Show"
        onGenerate={noop}
        onAdd={noop}
        onEditText={() => Promise.resolve(true)}
        onRemove={noop}
        onExportSrt={noop}
        onReveal={noop}
      />
    ));
    expect(captions).toContain("Hello there");
  });

  it("shows nothing when every save landed", () => {
    const p = project({ shots: [shot("s1")] });
    const html = within(createUnsavedTextStore(), <PlanShotRow story={story(p)} projectId={p.id} shot={p.shots[0]} number={1} canAsk={false} onModelMissing={noop} />);
    expect(html).not.toContain("unsaved-text");
  });
});
