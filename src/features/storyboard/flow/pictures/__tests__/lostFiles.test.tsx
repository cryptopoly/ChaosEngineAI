/**
 * A shot whose files are gone (ST-7): the Pictures and Clips steps count it as not made, name it on its row, and offer
 * to make it again or to find the file. A lost clip whose picture is there needs only a clip; when both are gone the
 * picture comes first. Mounted without a DOM; the picture's file is looked for with a stand-in.
 */
import { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { StoryboardGuide, StoryboardQuality, StoryboardShot } from "../../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options: Record<string, unknown> = {}) =>
      String(options.defaultValue ?? key)
        .replace(/\{n, plural, one \{([^}]*)\} other \{([^}]*)\}\}/g, (_m, one: string, other: string) => (options.n === 1 ? one : other).replace("#", String(options.n)))
        .replace(/\{(\w+)\}/g, (match, name: string) => (name in options ? String(options[name]) : match)),
  }),
}));
vi.mock("../../../lead/LeadHold", async (original) => ({ ...(await original<object>()), useLeadHold: () => null }));
vi.mock("../useFlowEstimates", () => ({ useFlowEstimates: () => ({}) }));
const files = vi.hoisted(() => ({ gone: [] as string[], asked: [] as string[] }));
vi.mock("../../../../../api", async (original) => ({
  ...(await original<object>()),
  fetchStoryboardFileBlobUrl: async (_project: string, rel: string) => {
    files.asked.push(rel);
    if (files.gone.includes(rel)) throw Object.assign(new Error("gone"), { status: 404 });
    return "blob:there";
  },
}));

import { mountHook } from "../../../__tests__/hookRunner";
import { batchArgs, batchRuns } from "../../../guide/stageLogic";
import { project, shot, take } from "../../../variations/__tests__/fixtures";
import { ClipsStep } from "../../ClipsStep";
import { ClipRow, type ClipRowProps } from "../../clips/ClipRow";
import { PicturesStep } from "../../PicturesStep";
import type { FlowStepProps } from "../../stepProps";
import { PictureRow, type PictureRowProps } from "../PictureRow";
import { canMakeClip, hasClipInFilm, hasPictureInFilm, lostFiles, missingClipIds, missingPictureIds } from "../makingLogic";

type El = ReactElement<Record<string, unknown>>;
function all(node: unknown, match: (el: El) => boolean, out: El[] = []): El[] {
  if (Array.isArray(node)) node.forEach((child) => all(child, match, out));
  if (!isValidElement(node)) return out;
  if (match(node as El)) out.push(node as El);
  return all((node as El).props.children, match, out);
}
function text(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(text).join("");
  return isValidElement(node) ? text((node as El).props.children as ReactNode) : "";
}
const button = (tree: unknown, label: string) => all(tree, (el) => el.type === "button" && text(el.props.children as ReactNode).includes(label))[0];
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));
const quality = { target: { width: 1280, height: 720 }, takes: {} } as unknown as StoryboardQuality;

function mount(Step: typeof PicturesStep, shots: StoryboardShot[], guide: Partial<StoryboardGuide> = {}) {
  const story = { op: vi.fn(async () => true), startBatch: vi.fn(async () => true), batch: null, waitingRuns: [], busy: false };
  const props = {
    story, project: { ...project(shots), references: { styles: [], characters: [], places: [] } }, guide: { quality, failures: [], ...guide } as unknown as StoryboardGuide,
    deps: {}, onTab: vi.fn(), onOpenShot: vi.fn(), focus: { shotId: null, onFocused: vi.fn(), editRequest: null, onEditRequestHandled: vi.fn() },
  } as unknown as FlowStepProps;
  const mounted = mountHook(() => Step(props) as El);
  return { story, tree: () => mounted.now };
}

const lostPicture = (id: string, more: Partial<StoryboardShot> = {}) => shot([take(`${id}-t`, 1, `${id}-p`, null)], { id, activeTake: `${id}-t`, status: "missing", ...more });
const lostClip = (id: string, more: Partial<StoryboardShot> = {}) => shot([take(`${id}-t`, 1, `${id}-p`, `${id}-c`)], { id, activeTake: `${id}-t`, status: "missing", ...more });
const ownClip = (id: string) => shot([{ ...take(`${id}-t`, 1, `${id}-p`, `${id}-c`), origin: "upload" }], { id, activeTake: `${id}-t`, status: "missing" });
const whole = (id: string) => shot([take(`${id}-t`, 1, `${id}-p`, `${id}-c`)], { id, activeTake: `${id}-t` });
const stillOf = (s: StoryboardShot) => s.takes[0].still as string;

beforeEach(() => {
  files.gone = [];
  files.asked = [];
});

describe("what a shot has lost", () => {
  it("is its picture when it has no clip, its clip when it has one, and both when the picture was looked for in vain", () => {
    expect(lostFiles(whole("a"))).toEqual({ clip: false, picture: false });
    expect(lostFiles(lostPicture("a"))).toEqual({ clip: false, picture: true });
    expect(lostFiles(lostClip("a"))).toEqual({ clip: true, picture: false });
    expect(lostFiles(lostClip("a"), new Set(["a"]))).toEqual({ clip: true, picture: true });
  });

  it("is made again: a lost picture as a picture, a lost clip from its picture", () => {
    const shots = [lostPicture("a"), lostClip("b"), whole("c"), lostClip("d", { locked: true })];
    expect(missingPictureIds(shots)).toEqual(["a"]);
    expect(missingClipIds(shots)).toEqual(["b"]);
    expect(shots.map((s) => hasPictureInFilm(s))).toEqual([false, true, true, true]);
    expect(shots.map(hasClipInFilm)).toEqual([false, false, true, false]);
    const both = new Set(["b"]);
    expect(missingPictureIds(shots, both)).toEqual(["a", "b"]);
    expect(missingClipIds(shots, both)).toEqual([]);
    expect(canMakeClip(lostClip("b", { startFrom: "text" }), both)).toBe(true); // it starts from its words
  });

  it("is never made in place of a clip the owner added, whatever the shot starts from", () => {
    const shots = [ownClip("a"), lostClip("b")];
    expect(missingClipIds(shots)).toEqual(["b"]);
    expect(batchArgs("missing", { shots }, null)?.shotIds).toEqual(["b"]);
  });
});

describe("the step line's button", () => {
  it("makes the lost ones too: a lost picture first, then the clip from it at the shot's size", () => {
    const p = { shots: [lostPicture("a"), lostClip("b", { clipSize: "full" }), whole("c"), lostClip("own", { startFrom: "upload" })] };
    expect(batchArgs("pictures", p, null)?.shotIds).toEqual(["a"]);
    expect(batchArgs("missing", p, null)?.shotIds).toEqual(["a", "b"]);
    expect(batchRuns("missing", p, null)).toEqual([
      { what: "still", shotIds: ["a"], force: false, draft: false },
      { what: "clip", shotIds: ["a"], force: false, draft: true },
      { what: "clip", shotIds: ["b"], force: false, draft: false },
    ]);
    expect(batchRuns("missing", p, null, new Set(["b"]))[0]).toEqual({ what: "still", shotIds: ["a", "b"], force: false, draft: false });
  });
});

describe("the Pictures step", () => {
  it("does not count a lost picture as made, and Make makes it again", () => {
    const m = mount(PicturesStep, [lostPicture("a"), whole("b")]);
    const progress = all(m.tree(), (el) => typeof el.props.text === "string" && (el.props.text as string).includes("picked picture"))[0];
    expect(progress.props.text).toBe("1 of 2 shots have a picked picture.");
    (button(m.tree(), "Make a picture for the 1 shot without one").props.onClick as () => void)();
    expect(m.story.startBatch).toHaveBeenCalledWith("still", ["a"], false, false);
  });

  it("looks for the picture of a shot that lost its clip, only then, and counts it lost when it is gone", async () => {
    const shots = [lostClip("a"), lostClip("b"), whole("c")];
    files.gone = [stillOf(shots[1])];
    const m = mount(PicturesStep, shots);
    await flush();
    expect(files.asked).toEqual([stillOf(shots[0]), stillOf(shots[1])]);
    (button(m.tree(), "Make a picture for the 1 shot without one").props.onClick as () => void)();
    expect(m.story.startBatch).toHaveBeenCalledWith("still", ["b"], false, false);
  });

  it("a picture that may not match the words says so, and is made again or kept (an older film)", () => {
    const m = mount(PicturesStep, [whole("a"), whole("b")], { unsurePictures: ["b"] });
    const [sure, unsure] = all(m.tree(), (el) => el.type === PictureRow).map((el) => el.props as unknown as PictureRowProps);
    const words = "This picture may not match the shot's words or the picture model";
    expect(renderToStaticMarkup(<PictureRow {...sure} />)).not.toContain(words);
    const row = (more: Partial<PictureRowProps> = {}) => renderToStaticMarkup(<PictureRow {...unsure} {...more} />).replace(/&#x27;/g, "'");
    expect(row()).toContain(words);
    expect(row()).toMatch(/>Make a new picture<\/button>[^]*>Keep this picture<\/button>/);
    expect(row({ slots: [{ key: "x", state: "running" }] as unknown as PictureRowProps["slots"] })).not.toContain(words); // a new one is on its way
    unsure.onRetry();
    expect(m.story.startBatch).toHaveBeenCalledWith("still", ["b"], false, false);
    unsure.onKeep?.();
    expect(m.story.op).toHaveBeenCalledWith("pick_take", { shotId: "b", takeId: "b-t" });
  });

  it("the row says the file is missing, and makes a new picture or finds the file", () => {
    const base = {
      project: { id: "p", references: { styles: [], characters: [], places: [] } }, shot: lostPicture("a"), number: 1, quality, slots: [], failure: null,
      count: 4, onCount: vi.fn(), perPicture: null, hold: null, makeOff: null, busy: false, onPick: vi.fn(), onMore: vi.fn(), onRetry: vi.fn(),
      onOpen: vi.fn(), onWords: vi.fn(), onEdit: vi.fn(), onTakes: vi.fn(), onGoShots: vi.fn(),
    } as unknown as PictureRowProps;
    const html = renderToStaticMarkup(<PictureRow {...base} />);
    expect(html).toContain(">File missing</span>");
    expect(html).not.toContain("In the film");
    expect(html).toContain("The file of this picture is missing.");
    expect(html).toContain(">Make a new picture</button>");
    expect(html).toContain(">Find the file</button>");
    expect(renderToStaticMarkup(<PictureRow {...base} shot={lostClip("a")} />)).not.toContain("missing"); // its picture is there
    expect(renderToStaticMarkup(<PictureRow {...base} shot={lostClip("a")} pictureLost />)).toContain("The file of this picture is missing.");
  });
});

describe("the Clips step", () => {
  it("does not count a lost clip, makes it again from its picture, and sends a lost picture to Pictures", async () => {
    const shots = [lostClip("a"), lostClip("b"), whole("c"), lostPicture("d")];
    files.gone = [stillOf(shots[1])];
    const m = mount(ClipsStep, shots);
    await flush();
    const progress = all(m.tree(), (el) => typeof el.props.text === "string" && (el.props.text as string).includes("clip in the film"))[0];
    expect(progress.props.text).toBe("1 of 4 shots have a clip in the film.");
    expect(text(m.tree())).toContain("2 shots have no picked picture yet.");
    (button(m.tree(), "Make a clip for the 1 shot without one").props.onClick as () => void)();
    await flush();
    expect(m.story.startBatch.mock.calls).toEqual([["clip", ["a"], false, true]]);
  });

  it("the row says which files are missing, with the way forward for each", () => {
    const base = {
      project: { id: "p" }, shot: lostClip("a"), number: 1, quality, slots: [], failure: null, count: 2, onCount: vi.fn(), perClip: null, perFullClip: null,
      hold: null, makeOff: null, busy: false, onSize: vi.fn(), onPick: vi.fn(), onMore: vi.fn(), onFull: vi.fn(), onRetry: vi.fn(), onOpen: vi.fn(),
      onTakes: vi.fn(), onGoPictures: vi.fn(), onEdit: vi.fn(),
    } as unknown as ClipRowProps;
    const clip = renderToStaticMarkup(<ClipRow {...base} />);
    expect(clip).toContain("The file of this clip is missing.");
    expect(clip).toContain(">Make a new clip</button>");
    expect(clip).toContain(">Find the file</button>");
    expect(clip).not.toContain("In the film");
    const both = renderToStaticMarkup(<ClipRow {...base} pictureLost />);
    expect(both).toContain("The files of this clip and its picture are missing. Make the picture again first.");
    expect(both).toContain(">Go to Pictures</button>");
    expect(both).not.toContain("Make a new clip");
    for (const footage of [lostClip("a", { startFrom: "upload" }), ownClip("a")]) {
      const own = renderToStaticMarkup(<ClipRow {...base} shot={footage} />);
      expect(own).toContain("The file of your footage is missing.");
      expect(own).toContain(">Find the file</button>");
      expect(own).not.toContain("Make a new clip");
    }
    expect(renderToStaticMarkup(<ClipRow {...base} shot={whole("a")} />)).not.toContain("missing");
  });
});
