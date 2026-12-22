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
});
