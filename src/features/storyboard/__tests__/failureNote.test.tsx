/**
 * A failed picture or clip on its row (SF-06): one button per action code, the technical text folded away, the run that
 * failed sent again as it was asked for, and a failed new take of a shot that keeps an older one, with a way to take
 * the note off. Mounted without a DOM.
 */
import { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeAll, describe, expect, it, vi } from "vitest";
import { initI18n } from "../../../i18n";
import type { StoryboardBatchRecord, StoryboardFailure } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { FailureNote, failedRun, failureWay, type FailureNoteProps } from "../FailureNote";
import { project, shot, take } from "../variations/__tests__/fixtures";
import { OpenFilmSettings } from "../WaitingModelHelp";
import { mountHook } from "./hookRunner";

const now = { atFull: true, waiting: false, noModel: false, lipSync: false };
const failure = (over: Partial<StoryboardFailure> = {}): StoryboardFailure => ({
  shotId: "a", kind: "clip", code: "unknown", message: "", action: "retry", error: "Traceback: odd", batchId: "b1", ...over,
});

type El = ReactElement<Record<string, unknown>>;
function buttons(node: unknown, out: El[] = []): El[] {
  if (Array.isArray(node)) node.forEach((child) => buttons(child, out));
  else if (isValidElement(node)) {
    if (node.type === "button") out.push(node as El);
    buttons((node as El).props.children, out);
  }
  return out;
}

function mount(over: Partial<StoryboardFailure>, props: Partial<FailureNoteProps> = {}, batch: Partial<StoryboardBatchRecord> = {}) {
  const s = shot([take("t1", 1, "p", "c")], { id: "a", clipSize: "full" } as never);
  const film = { ...project([s]), batches: [{ id: "b1", what: "clip", draft: false, results: [{ shotId: "a", kind: "clip", state: "failed" }], ...batch }] } as never;
  const story = { op: vi.fn(async () => true), startBatch: vi.fn(async () => true) };
  const all: FailureNoteProps = { failure: failure(over), story: story as never, project: film, shot: s, noModel: false, off: null, onOpenAppTab: vi.fn(), onWords: vi.fn(), ...props };
  return { story, all, tree: () => mountHook(() => FailureNote(all) as El).now, html: () => renderToStaticMarkup(<OpenFilmSettings.Provider value={vi.fn()}><FailureNote {...all} /></OpenFilmSettings.Provider>) };
}
const labels = (html: string) => [...html.matchAll(/<button[^>]*>([^<]+)<\/button>/g)].map((m) => m[1]);
const press = (tree: ReactNode, n = 0) => (buttons(tree)[n].props.onClick as () => void)();
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("a failed picture or clip", () => {
  beforeAll(async () => {
    await initI18n({ forceLocale: "en" });
  });

  it("gets the one thing that helps", () => {
    const way = (code: string, action: string, over = {}, older = false) => failureWay({ code, action, older } as never, { ...now, ...over });
    expect(way("out-of-memory", "smaller-size")).toBe("draft");
    expect(way("out-of-memory", "smaller-size", { atFull: false })).toBe("overview");
    expect(way("out-of-memory", "smaller-size", {}, true)).toBe("retry");
    expect(way("out-of-memory", "smaller-size", { smaller: true }, true)).toBe("overview");  // only a draft was made here
    expect(way("size-over-cap", "smaller-size", { smaller: true }, true)).toBe("overview");
    expect(way("size-over-cap", "smaller-size", { atFull: false })).toBe("overview");
    expect(way("model-missing", "open-models", { noModel: true })).toBe("models");
    expect(way("engine-missing", "open-models", { noModel: true, waiting: true })).toBe("waiting");
    expect(way("model-missing", "open-models")).toBe("retry");  // it is there by now
    expect(way("download-blocked", "open-models")).toBe("models");
    expect(way("references-unsupported", "open-models")).toBe("overview");
    expect(way("needs-nvidia", "open-models")).toBe("overview");  // the film's clip model is chosen there
    expect(way("lipsync-model", "open-models", { lipSync: true })).toBe("lipSync");
    expect(way("lipsync-model", "open-models")).toBe("retry");
    expect(way("video-tools-missing", "install-video-tools")).toBe("videoTools");
    expect(way("no-prompt", "edit-shot")).toBe("words");
    expect(way("disk-full", "free-disk")).toBe("disk");
    expect(way("unknown", "retry")).toBe("retry");
  });

  it("says why, with the technical text folded away", () => {
    const html = mount({ code: "disk-full", action: "free-disk", error: "[Errno 28] No space left on device" }).html();
    expect(html).toContain("The disk is full, so the shot could not be saved.");
    expect(labels(html)).toEqual(["See what takes up space", "Try again"]);
    expect(html).toMatch(/<details class="debug-details"><summary>Technical details<\/summary><pre>\[Errno 28\] No space left on device<\/pre>/);
    expect(labels(mount({ code: "references-unsupported", action: "open-models" }).html())).toEqual(["Go to Overview", "Try again"]);
    expect(labels(mount({ code: "model-missing", action: "open-models" }, { noModel: true, off: "No model." }).html())).toEqual(["Open Video Models"]);
    expect(labels(mount({ kind: "still", code: "model-missing", action: "open-models" }, { noModel: true, off: "No model." }).html())).toEqual(["Open Image Models"]);
  });

  it("makes a clip that did not fit at the draft size, and any other once more as it was asked for", async () => {
    const big = mount({ code: "out-of-memory", action: "smaller-size" });
    press(big.tree());
    await flush();
    expect(big.story.op).toHaveBeenCalledWith("set_clip_size", { size: "draft", shotIds: ["a"] });
    expect(big.story.startBatch).toHaveBeenCalledWith("clip", ["a"], false, true, undefined);
    const again = mount({});
    press(again.tree());
    expect(again.story.startBatch).toHaveBeenCalledWith("clip", ["a"], false, false, undefined);
    expect(failedRun({ what: "more-clips" } as never, { kind: "clip" }, true, "t1")).toEqual({ what: "more-clips", draft: true, extra: { count: 1, takeId: "t1" } });
    expect(failedRun({ what: "more-stills" } as never, { kind: "still" }, true)).toEqual({ what: "more-stills", draft: false, extra: { count: 1 } });
    expect(failedRun({ what: "redo-clip" } as never, { kind: "clip" }, true)).toEqual({ what: "redo-clip", draft: false });
    expect(failedRun({ what: "both" } as never, { kind: "still" }, true)).toEqual({ what: "still", draft: false });
  });

  it("does not ask for the same size again when only a draft of it was made here", () => {
    const oom = { code: "out-of-memory", action: "smaller-size", older: true, key: "k" } as const;
    const film = (pass: string) => ({ shot: shot([{ ...take("t1", 1, "p", "c"), renderPass: pass } as never], { id: "a", clipSize: "full" } as never) });
    expect(labels(mount(oom, film("draft")).html())).toEqual(["Go to Overview", "Try again"]);
    expect(labels(mount(oom, film("final")).html())).toEqual(["Try again"]);
    const draftRun = { results: [{ shotId: "a", kind: "clip", state: "failed", draft: true }] as never };
    expect(labels(mount(oom, film("draft"), draftRun).html())).toEqual(["Try again"]);  // the size that failed is the draft's
  });

  it("says that an older clip stays, and can be taken off the shot", () => {
    const m = mount({ older: true, key: "failed:b1-a-clip" }, {}, { what: "more-clips", results: [{ shotId: "a", kind: "clip", state: "failed", draft: true, fromTake: "t1" }] as never });
    expect(m.html()).toContain("The new clip was not made; the one in the film stays. The shot did not render.");
    press(m.tree(), 0);
    expect(m.story.startBatch).toHaveBeenCalledWith("more-clips", ["a"], false, true, { count: 1, takeId: "t1" });
    press(m.tree(), 1);
    expect(m.story.op).toHaveBeenCalledWith("set_flow", { checksKept: ["failed:b1-a-clip"] });
    expect(mount({}).html()).not.toContain("Dismiss");
  });
});
