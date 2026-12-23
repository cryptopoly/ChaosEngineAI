import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { PlanShotRow } from "../PlanShotRow";
import { SongLyrics } from "../song/SongLyrics";
import { SongRuler } from "../song/SongRuler";
import { createUnsavedTextStore, UnsavedTextContext, type UnsavedTextStore } from "../unsavedText";
import { UnsavedTextNotice } from "../useUnsavedText";
import { mountHook } from "./hookRunner";

vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, options: { defaultValue: string }) => options.defaultValue }) }));
vi.mock("../../../api/storyboard", () => ({ getLyricsSpeechStatus: () => new Promise(() => undefined) }));

type El = ReactElement<Record<string, unknown>>;
function find(tree: unknown, is: (el: El) => boolean): El | null {
  if (Array.isArray(tree)) return tree.map((one) => find(one, is)).find(Boolean) ?? null;
  const el = tree as El | null;
  if (!el || typeof el !== "object" || !el.props) return null;
  if (is(el)) return el;
  return find(el.props.children, is);
}
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

/** Words in a field, left on their way as the page goes: the next page has them (QA C). */
describe("a field left and the page gone while the save is on its way", () => {
  let store: UnsavedTextStore;
  const context = UnsavedTextContext as unknown as { _currentValue: UnsavedTextStore };
  const real = context._currentValue;
  /** What a page opened now would find for the field. */
  const after = (key: string) => createUnsavedTextStore("p1").get(key);

  beforeEach(() => {
    const storage = new Map<string, string>();
    vi.stubGlobal("window", new EventTarget());
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => storage.get(key) ?? null, setItem: (key: string, text: string) => storage.set(key, text),
      removeItem: (key: string) => storage.delete(key),
    });
    store = context._currentValue = createUnsavedTextStore("p1");
  });
  afterEach(() => {
    context._currentValue = real;
    vi.unstubAllGlobals();
  });

  /** Types in the box that `tree` holds and leaves it; the returned call answers the save. */
  async function type(tree: () => unknown, is: (el: El) => boolean, text: string) {
    (find(tree(), is)!.props.onChange as (event: unknown) => void)({ target: { value: text } });
    await flush();
    (find(tree(), is)!.props.onBlur as () => void)();
    await flush();
  }

  it("the song's lyrics, and a save that fails says so", async () => {
    let answer: (ok: boolean) => void = () => undefined;
    const story = { op: vi.fn(() => new Promise<boolean>((resolve) => { answer = resolve; })) };
    const song = { lyrics: ["Rain"], seconds: 20, sections: [] };
    const page = mountHook(() => SongLyrics({ story: story as never, song: song as never, projectId: "p1" }));
    await type(() => page.now, (el) => el.type === "textarea", "Rain\nof neon");
    expect(after("song:lyrics")).toMatchObject({ text: "Rain\nof neon", base: "Rain" });
    answer(false);
    await flush();
    expect(find(page.now, (el) => el.type === UnsavedTextNotice)?.props.entry).toMatchObject({ text: "Rain\nof neon", kind: "failed" });
    page.unmount();
  });

  it("a line break moved in the lyrics is a change like any other: refused, it is offered, also after a reload", async () => {
    const story = { op: vi.fn(async () => false) };
    const song = { lyrics: ["Rain of neon", "on the road"], seconds: 20, sections: [] };
    const open = () => mountHook(() => SongLyrics({ story: story as never, song: song as never, projectId: "p1" }));
    const page = open();
    await type(() => page.now, (el) => el.type === "textarea", "Rain\nof neon on the road");
    const offered = { text: "Rain\nof neon on the road", base: "Rain of neon\non the road" };
    expect(find(page.now, (el) => el.type === UnsavedTextNotice)?.props.entry).toMatchObject(offered);
    page.unmount();
    store = context._currentValue = createUnsavedTextStore("p1"); // the page is loaded again
    const next = open();
    expect(find(next.now, (el) => el.type === UnsavedTextNotice)?.props.entry).toMatchObject(offered);
    next.unmount();
  });

  it("Discard my text takes the refused words out of the field, and they do not come back", async () => {
    const story = { op: vi.fn(async () => false) };
    const song = { lyrics: ["Rain"], seconds: 20, sections: [] };
    const page = mountHook(() => SongLyrics({ story: story as never, song: song as never, projectId: "p1" }));
    const box = (el: El) => el.type === "textarea";
    await type(() => page.now, box, "Rain\nof neon");
    (find(page.now, (el) => el.type === UnsavedTextNotice)!.props.onDismiss as () => void)();
    await flush();
    expect(find(page.now, box)!.props.value).toBe("Rain");
    (find(page.now, box)!.props.onBlur as () => void)();
    window.dispatchEvent(new Event("pagehide"));
    expect(story.op).toHaveBeenCalledTimes(1);
    expect(after("song:lyrics")).toBeNull();
    page.unmount();
  });

  it("Discard my text leaves words typed since in the field", async () => {
    const song = { lyrics: ["Rain"], seconds: 20, sections: [] };
    const page = mountHook(() => SongLyrics({ story: { op: vi.fn(async () => false) } as never, song: song as never, projectId: "p1" }));
    const box = (el: El) => el.type === "textarea";
    await type(() => page.now, box, "Rain\nof neon");
    (find(page.now, box)!.props.onChange as (event: unknown) => void)({ target: { value: "Rain\nof neon, and more" } });
    await flush();
    (find(page.now, (el) => el.type === UnsavedTextNotice)!.props.onDismiss as () => void)();
    await flush();
    expect(find(page.now, box)!.props.value).toBe("Rain\nof neon, and more");
    expect(find(page.now, (el) => el.type === UnsavedTextNotice)).toBeNull();
    page.unmount();
  });

  it("a save the backend took, on a page whose project does not have the words yet: they are kept until it does", async () => {
    const op = vi.fn(async () => true);
    const song = { lyrics: ["Rain"], seconds: 20, sections: [] };
    const lyrics = mountHook(() => SongLyrics({ story: { op } as never, song: song as never, projectId: "p1" }));
    await type(() => lyrics.now, (el) => el.type === "textarea", "Rain\nof neon");
    const shot = { id: "s1", title: "Gate", stillPrompt: "a gate", motionPrompt: "", seconds: 4, takes: [], status: "idle", startFrom: "generate" };
    const row = mountHook(() => PlanShotRow({ story: { op }, projectId: "p1", shot, number: 1 } as never));
    await type(() => row.now, (el) => el.type === "textarea", "a gate in fog");
    await type(() => row.now, (el) => el.type === "input" && el.props.type === "number", "6");
    expect(op).toHaveBeenCalledTimes(3);
    window.dispatchEvent(new Event("pagehide"));
    expect(after("song:lyrics")).toEqual({ text: "Rain\nof neon", kind: "left", base: "Rain" });
    expect(after("plan:s1:stillPrompt")).toEqual({ text: "a gate in fog", kind: "left", base: "a gate" });
    expect(after("plan:s1:seconds")).toEqual({ text: "6", kind: "left", base: "4.0" });
    for (const page of [lyrics, row]) page.unmount();
  });

  it("lyrics that landed as the page went are not offered, blank lines and spaces or not", async () => {
    const story = { op: vi.fn(() => new Promise<boolean>(() => undefined)) };
    const open = (lyrics: string[]) => mountHook(() => SongLyrics({ story: story as never, song: { lyrics, seconds: 20, sections: [] } as never, projectId: "p1" }));
    const page = open(["Rain"]);
    await type(() => page.now, (el) => el.type === "textarea", "Rain \r\n\n of  neon\n");
    window.dispatchEvent(new Event("pagehide"));
    page.unmount();
    store = context._currentValue = createUnsavedTextStore("p1");
    const next = open(["Rain", "of neon"]);
    expect(find(next.now, (el) => el.type === UnsavedTextNotice)).toBeNull();
    expect(after("song:lyrics")).toBeNull();
    next.unmount();
  });

  it("words typed and never sent, since the page went first: lyrics, a section's name, a shot's words", async () => {
    const op = vi.fn(async () => true);
    const typing = (is: (el: El) => boolean, tree: () => unknown, text: string) => (find(tree(), is)!.props.onChange as (event: unknown) => void)({ target: { value: text } });
    const lyrics = mountHook(() => SongLyrics({ story: { op } as never, song: { lyrics: ["Rain"], seconds: 20, sections: [] } as never, projectId: "p1" }));
    typing((el) => el.type === "textarea", () => lyrics.now, "Rain\nof neon");
    const shot = { id: "s1", title: "Gate", stillPrompt: "a gate", motionPrompt: "", seconds: 4, takes: [], status: "idle", startFrom: "generate" };
    const row = mountHook(() => PlanShotRow({ story: { op }, projectId: "p1", shot, number: 1 } as never));
    typing((el) => el.type === "textarea", () => row.now, "a gate in fog");
    await flush();
    typing((el) => el.type === "input" && el.props.type === "number", () => row.now, "6");
    // A section's box hands its text to the notice below it, which keeps it.
    const ruler = mountHook(() => SongRuler({ seconds: 20, sections: [{ label: "intro", start: 0, end: 20 }] as never, onRename: op }));
    (find(ruler.now, (el) => el.type === "button")!.props.onClick as () => void)();
    await flush();
    const below = find(ruler.now, (el) => el.props.typed === "intro")!;
    const Section = below.type as (props: object) => unknown;
    const section = mountHook(() => Section({ ...below.props, typed: "chorus" }));
    const idle = mountHook(() => Section({ ...below.props, index: 1, typed: null }));
    await flush();
    window.dispatchEvent(new Event("pagehide"));
    expect(op).not.toHaveBeenCalled();
    expect(after("song:lyrics")).toEqual({ text: "Rain\nof neon", kind: "left", base: "Rain" });
    expect(after("plan:s1:stillPrompt")).toEqual({ text: "a gate in fog", kind: "left", base: "a gate" });
    expect(after("plan:s1:seconds")).toEqual({ text: "6", kind: "left", base: "4.0" });
    expect(after("plan:s1:title")).toBeNull();
    expect(after("song:section:0")).toEqual({ text: "chorus", kind: "left", base: "intro" });
    expect(after("song:section:1")).toBeNull();
    for (const page of [lyrics, row, ruler, section, idle]) page.unmount();
  });

  it("a shot's words in the plan", async () => {
    const story = { op: vi.fn(() => new Promise<boolean>(() => undefined)) };
    const shot = { id: "s1", title: "Gate", stillPrompt: "a gate", motionPrompt: "", seconds: 4, takes: [], status: "idle", startFrom: "generate" };
    const page = mountHook(() => PlanShotRow({ story, projectId: "p1", shot, number: 1 } as never));
    await type(() => page.now, (el) => el.type === "textarea", "a gate in fog");
    expect(store.get("plan:s1:stillPrompt")?.kind).toBe("sending");
    expect(after("plan:s1:stillPrompt")).toMatchObject({ text: "a gate in fog", base: "a gate" });
    page.unmount();
  });

  it("a section's name on the song", async () => {
    const onRename = vi.fn(() => new Promise<boolean>(() => undefined));
    const sections = [{ label: "intro", start: 0, end: 10 }, { label: "verse", start: 10, end: 20 }];
    const page = mountHook(() => SongRuler({ seconds: 20, sections: sections as never, onRename }));
    (find(page.now, (el) => el.type === "button" && el.props.children === "verse")!.props.onClick as () => void)();
    await flush();
    await type(() => page.now, (el) => el.type === "input", "chorus");
    expect(onRename).toHaveBeenCalledWith(1, "chorus");
    expect(after("song:section:1")).toMatchObject({ text: "chorus", base: "verse" });
    page.unmount();
  });

  it("a section's box opened and left as it was keeps the name offered under it", async () => {
    store.set("song:section:0", { text: "chorus", kind: "failed", base: "intro" });
    const onRename = vi.fn(() => undefined);
    const page = mountHook(() => SongRuler({ seconds: 20, sections: [{ label: "intro", start: 0, end: 20 }] as never, onRename }));
    for (const text of ["intro", " intro ", "  "]) {
      (find(page.now, (el) => el.type === "button" && el.props.children === "intro")!.props.onClick as () => void)();
      await flush();
      await type(() => page.now, (el) => el.type === "input", text);
      expect(store.get("song:section:0")).toMatchObject({ text: "chorus" });
    }
    expect(onRename).not.toHaveBeenCalled();
    page.unmount();
  });
});
