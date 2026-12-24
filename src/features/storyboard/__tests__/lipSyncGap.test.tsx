/**
 * A film with a vocal its clips model cannot follow (SF-01): Do the rest stops before Start and names the model to use
 * or to get with its size, the two ways on work, and a refused start says the same in the app's language.
 */
import i18next from "i18next";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeAll, describe, expect, it, vi } from "vitest";
import type { LeadReady } from "../../../api/storyboardLead";
import { initI18n } from "../../../i18n";
import type { LipSyncGap, ModelAdvicePick, StoryboardProject, StoryboardShot } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { restProblems, restRows } from "../flow/rest/restLogic";
import { LipSyncGapContext, LipSyncGapNote, lipSyncGapText, vocalsKey } from "../LipSyncGap";
import { refusalText } from "../WaitingModelHelp";

const pick = (over: Partial<ModelAdvicePick> = {}): ModelAdvicePick => ({
  job: "clip-from-picture", pick: "best", id: "sings", name: "Vid Sings", reason: "", thin: false, tight: false, installed: false, sizeGb: 20.8, gated: false, ...over,
});
const gap = (over: Partial<LipSyncGap> = {}): LipSyncGap => ({ shotIds: ["a", "b"], model: "Vid Plain", chosen: false, pick: pick(), ...over });

const film = {
  id: "p1", revision: 1, references: { styles: [], characters: [], places: [] },
  shots: ["a", "b", "c"].map((id) => ({ id, startFrom: "generate", clipSize: "draft", takes: [], activeTake: null, status: "idle" })),
} as unknown as StoryboardProject;
const ready = (lipSync?: LipSyncGap, over = {}): LeadReady => ({
  lines: [{ id: "clips", level: "stop", code: "safe", model: "Vid Plain", lipSync, ...over }], resolutions: {}, roomGb: 24, lookModels: [], canStart: false,
});
const facts = { chatLoaded: true, chatInstalled: 1, preferredChat: null };
const rows = (draftIds: string[]) => restRows({ current: "clips", steps: [{ id: "clips", state: "todo", draftIds, fullIds: [] }] }, film, null);

describe("a film with a vocal its clips model cannot follow", () => {
  beforeAll(async () => {
    await initI18n({ forceLocale: "en" });
  });

  it("stops Do the rest only when the run would make such a clip, and says one thing about the clips model", () => {
    expect(restProblems(rows(["a", "c"]), { ...facts, ready: ready(gap()) }).map((p) => p.kind)).toEqual(["lipSync"]);
    expect(restProblems(rows(["c"]), { ...facts, ready: ready(gap()) })).toEqual([]);
    expect(restProblems(rows(["a"]), { ...facts, ready: ready() })).toEqual([]);
    const none = ready(gap({ model: null }), { code: "missing", model: null });
    expect(restProblems(rows(["a"]), { ...facts, ready: none }).map((p) => p.kind)).toEqual(["lipSync"]);
  });

  it("says what the clips model lacks too when no model can lip-sync here: without the vocals nothing could be made either", () => {
    const none = { code: "missing", model: null } as const;
    expect(restProblems(rows(["a"]), { ...facts, ready: ready(gap({ pick: null }), none) }).map((p) => p.kind)).toEqual(["noClips", "lipSync"]);
    const waiting = { ...none, waiting: { id: "plain", name: "Vid Plain" } };
    expect(restProblems(rows(["a"]), { ...facts, ready: ready(gap({ pick: null }), waiting) }).map((p) => p.kind)).toEqual(["waiting", "lipSync"]);
    expect(restProblems(rows(["a"]), { ...facts, ready: ready(gap(), waiting) }).map((p) => p.kind)).toEqual(["lipSync"]);
  });

  it("is read again whenever the shots it is about change: clips made first and vocals given afterwards too", () => {
    const made = { takes: [{ id: "t", clip: "c.mp4", still: "s.png" }], activeTake: "t" };
    const shot = (over: object) => ({ id: "a", startFrom: "generate", vocalClip: null, locked: false, status: "done", ...made, ...over }) as unknown as StoryboardShot;
    const steps = [
      shot({}),                                                 // its clip is made, with no vocal
      shot({ vocalClip: "v.wav", status: "stale" }),            // then it is given one: the clip no longer goes with it
      shot({ vocalClip: "v.wav" }),                             // made again, in sync
      shot({ vocalClip: "v.wav", status: "failed" }),
    ].map((one) => vocalsKey([one, shot({ id: "b" })]));
    expect(new Set(steps.slice(0, 3)).size).toBe(3);
    expect(steps[3]).toBe(steps[1]);
    const waits = { vocalClip: "v.wav", takes: [], activeTake: null, status: "idle" };
    expect(vocalsKey([shot(waits)])).toBe(steps[1]);
    expect(vocalsKey([shot({ ...waits, locked: true })])).not.toBe(steps[1]);
    expect(vocalsKey([shot({ vocalClip: "v.wav", startFrom: "upload" })])).toBe(vocalsKey([shot({})]));  // no clip is made for it
  });

  it("names the model and its size", () => {
    expect(lipSyncGapText(gap())).toBe("2 shots have a vocal to lip-sync, and Vid Plain cannot do that. Vid Sings can, after a download of 20.8 GB. It then makes every clip of this film.");
    expect(lipSyncGapText(gap({ shotIds: ["a"], model: null, pick: pick({ installed: true }) }))).toBe(
      "1 shot has a vocal to lip-sync, and no clip model that can do that is ready. Vid Sings can. It then makes every clip of this film.");
    expect(lipSyncGapText(gap({ pick: null }))).toContain("None that can runs on this computer.");
    // A Carry on that the backend refused says it the same way.
    expect(refusalText("Vid Plain cannot lip-sync here. Vid Sings can (20.8 GB): get it.", ready(gap()))).toBe(lipSyncGapText(gap()));
    expect(refusalText("The disk is full.", ready(gap()))).toBe("The disk is full.");
    expect(i18next.language).toBe("en");
  });

  it("offers the model that can, the way to get it or its engine, and the film without lip sync", () => {
    const shown = (over: Partial<LipSyncGap>) => {
      const deps = { gap: gap(over), op: vi.fn(async () => true), onOpenAppTab: vi.fn() };
      const html = renderToStaticMarkup(<LipSyncGapContext.Provider value={deps}><LipSyncGapNote /></LipSyncGapContext.Provider>);
      return [...html.matchAll(/<button[^>]*>([^<]+)<\/button>/g)].map((m) => m[1]);
    };
    expect(shown({})).toEqual(["Get Vid Sings", "Film without lip sync"]);
    expect(shown({ pick: pick({ installed: true }) })).toEqual(["Switch to Vid Sings", "Film without lip sync"]);
    const engineMissing = { engine: "ltx2-mlx", name: "LTX-2.3 MLX", installable: true, message: "" } as unknown as ModelAdvicePick["engineMissing"];
    expect(shown({ pick: pick({ installed: true, engineMissing }) })).toEqual(["Open Video Studio", "Film without lip sync"]);
    expect(shown({ pick: null })).toEqual(["Film without lip sync"]);
    expect(renderToStaticMarkup(<LipSyncGapNote />)).toBe("");
  });
});
