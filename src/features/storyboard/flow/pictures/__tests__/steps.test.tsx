/**
 * What the Pictures and Clips steps send, mounted without a DOM (WP5): Make every missing picture or clip (one run per
 * size), Variations, a pick and its note, the size switches, Make at full size, Shorten to N s, and nothing while the
 * lead holds the project. Rows are drawn to markup for what they show. Translations, the lead's hold and the estimates
 * are stand-ins.
 */
import { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardEstimate } from "../../../../../api/storyboard";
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
const hold = vi.hoisted(() => ({ value: null as string | null }));
vi.mock("../../../lead/LeadHold", async (original) => ({ ...(await original<object>()), useLeadHold: () => hold.value }));
const answers = vi.hoisted(() => ({ value: {} as Record<string, unknown>, asked: [] as Record<string, unknown>[] }));
vi.mock("../useFlowEstimates", () => ({
  useFlowEstimates: (_id: string, _rev: number, requests: Record<string, unknown>) => {
    answers.asked.push(requests);
    return answers.value;
  },
}));

import { mountHook } from "../../../__tests__/hookRunner";
import { project, shot, take } from "../../../variations/__tests__/fixtures";
import { ClipsStep } from "../../ClipsStep";
import { ClipRow, type ClipRowProps } from "../../clips/ClipRow";
import { SizeSwitch } from "../../clips/SizeSwitch";
import { PicturesStep } from "../../PicturesStep";
import type { FlowStepProps } from "../../stepProps";
import { LipSyncGapContext } from "../../../LipSyncGap";
import { StepModelNote } from "../../../WaitingModelHelp";
import { PictureRow, type PictureRowProps } from "../PictureRow";

type El = ReactElement<Record<string, unknown>>;

function all(node: unknown, match: (el: El) => boolean, out: El[] = []): El[] {
  if (Array.isArray(node)) {
    node.forEach((child) => all(child, match, out));
    return out;
  }
  if (!isValidElement(node)) return out;
  const el = node as El;
  if (match(el)) out.push(el);
  all(el.props.children, match, out);
  return out;
}

function text(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(text).join("");
  return isValidElement(node) ? text((node as El).props.children as ReactNode) : "";
}

const button = (tree: unknown, label: string) => all(tree, (el) => el.type === "button" && text(el.props.children as ReactNode).includes(label))[0];
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

const quality = {
  target: { width: 1280, height: 720 },
  draftSize: { width: 640, height: 360 },
  draftClipSize: { width: 640, height: 352 },
  takes: {},
} as unknown as StoryboardQuality;

function mount(Step: typeof PicturesStep, shots: StoryboardShot[], guide: Partial<StoryboardGuide> = {}, batch: unknown = null, videoModel: string | null = null) {
  const film = project(shots);
  const p = { ...film, defaults: { ...film.defaults, videoModel }, references: { styles: [], characters: [], places: [] } } as unknown as FlowStepProps["project"];
  const story = {
    op: vi.fn(async () => true),
    startBatch: vi.fn(async () => true),
    batch,
    waitingRuns: [],
    busy: false,
  } as unknown as FlowStepProps["story"];
  const onTab = vi.fn();
  const onOpenShot = vi.fn();
  const props = {
    story, project: p, guide: { quality, failures: [], ...guide } as unknown as StoryboardGuide, deps: {} as FlowStepProps["deps"],
    onTab, onOpenShot, focus: { shotId: null, onFocused: vi.fn(), editRequest: null, onEditRequestHandled: vi.fn() },
  } as unknown as FlowStepProps;
  answers.asked = [];
  const mounted = mountHook(() => Step(props) as El);
  return { story: story as unknown as { op: ReturnType<typeof vi.fn>; startBatch: ReturnType<typeof vi.fn> }, onTab, onOpenShot, tree: () => mounted.now };
}

describe("the Pictures step", () => {
  const shots = () => [
    shot([], { id: "a", title: "Dawn" }),
    shot([take("t1", 1, "p", "c"), take("t2", 2, "q", null)], { id: "b", activeTake: "t1" }),
    shot([], { id: "c", startFrom: "text" }),
  ];

  it("makes every missing picture with the film's picture model at full size, and prices one picture that way", () => {
    answers.value = { picture: { seconds: 60, stills: 2, basis: "measured", imageModel: "Picture model" } as StoryboardEstimate };
    const m = mount(PicturesStep, shots());
    expect(answers.asked[0]).toEqual({ picture: { what: "more-stills", shotIds: ["a", "b"], count: 1, draft: false } });
    const make = button(m.tree(), "Make a picture for the 1 shot without one");
    (make.props.onClick as () => void)();
    expect(m.story.startBatch).toHaveBeenCalledWith("still", ["a"], false, false);
    const time = all(m.tree(), (el) => typeof el.props.what === "string")[0].props as { what: string; figure: unknown };
    expect(time.what).toBe("1 picture with Picture model");
    expect(time.figure).toEqual({ seconds: 30, measured: true });
    expect(text(m.tree() as ReactNode)).toContain("Style and cast pictures still to make come on top.");
  });

  it("offers no second Make while a run works or waits to be resumed: it would make the same pictures twice (ST-5)", () => {
    for (const state of ["queued", "running", "paused"]) {
      const m = mount(PicturesStep, shots(), {}, { id: "b1", state, results: [{ shotId: "a", kind: "still", state: "queued" }] });
      expect(button(m.tree(), "Make a picture for")).toBeUndefined();
    }
  });

  it("Variations sends more-stills at full size with the count picked on the row", () => {
    const m = mount(PicturesStep, shots());
    const row = () => all(m.tree(), (el) => el.type === PictureRow).find((el) => (el.props as unknown as PictureRowProps).shot.id === "b")!.props as unknown as PictureRowProps;
    row().onCount(2);
    return flush().then(() => {
      row().onMore();
      expect(m.story.startBatch).toHaveBeenCalledWith("more-stills", ["b"], false, false, { count: 2 });
    });
  });

  it("picking another picture says the clip stays behind and offers Clips", async () => {
    const m = mount(PicturesStep, shots());
    const row = () => all(m.tree(), (el) => el.type === PictureRow).find((el) => (el.props as unknown as PictureRowProps).shot.id === "b")!.props as unknown as PictureRowProps;
    row().onPick({ key: "q", number: 2, take: take("t2", 2, "q", null), pickTake: "t2", picked: false, clips: 0, draft: false });
    await flush();
    await flush();
    expect(m.story.op).toHaveBeenCalledWith("pick_take", { shotId: "b", takeId: "t2" });
    const notice = row().notice as ReactNode;
    expect(text(notice)).toContain("Picture 2 is in the film. The clip in the film was made from another picture");
  });

  it("with no picture model installed, Make is held and says why; picking still works", () => {
    answers.value = { picture: { seconds: null, stills: 1, basis: "estimated", missing: ["No image model is installed."] } as unknown as StoryboardEstimate };
    try {
      const m = mount(PicturesStep, shots());
      const make = button(m.tree(), "Make a picture");
      expect(make.props.disabled).toBe(true);
      expect(make.props.title).toBe("No image model is installed.");
      const [note] = all(m.tree(), (el) => el.type === StepModelNote);
      expect(note.props).toMatchObject({ kind: "image", reason: "No image model is installed.", id: make.props["aria-describedby"] });
      const row = all(m.tree(), (el) => el.type === PictureRow)[1].props as unknown as PictureRowProps;
      expect(row.hold).toBeNull();
      expect(row.makeOff).toBe("No image model is installed.");
    } finally {
      answers.value = {};
    }
  });

  it("with nothing to make, says why instead of offering a dead button", () => {
    const m = mount(PicturesStep, [shot([], { id: "a", locked: true }), shot([take("t", 1, "p", null)], { id: "b", activeTake: "t" })]);
    expect(all(m.tree(), (el) => el.type === "button" && text(el.props.children as ReactNode).startsWith("Make a picture"))).toHaveLength(0);
    expect(text(m.tree().props.children as ReactNode)).toContain("1 locked shot has no picture: Make leaves it out.");
  });

  it("does nothing while the lead holds the project", () => {
    hold.value = "The lead is working";
    try {
      const m = mount(PicturesStep, shots());
      expect(button(m.tree(), "Make a picture").props.disabled).toBe(true);
    } finally {
      hold.value = null;
    }
  });

  it("counts the pictures made among the shots that make one, as the step bar does (review m6)", () => {
    const m = mount(PicturesStep, shots());
    const progress = all(m.tree(), (el) => typeof el.props.text === "string" && (el.props.text as string).includes("picked picture"))[0].props as { text: string; total: number };
    expect(progress.text).toBe("1 of 2 shots have a picked picture.");
    expect(progress.total).toBe(2);
  });

  it("Write the words goes to the shot on Shots with its words focused (review M6)", () => {
    const m = mount(PicturesStep, [shot([], { id: "a", stillPrompt: "" }), shot([], { id: "b" })]);
    (button(m.tree(), "Write the words").props.onClick as () => void)();
    expect(m.onOpenShot).toHaveBeenLastCalledWith("a", "words");
  });

  it("a row shows its references, its pictures with the one in the film, and why a shot needs no picture", () => {
    const base: PictureRowProps = {
      project: { id: "p", references: { styles: [], characters: [{ id: "c1", name: "Ada", description: "", images: [], inEveryShot: true }], places: [] } } as never,
      shot: shot([take("t1", 1, "p", null), take("t2", 2, "q", null)], { activeTake: "t2", referenceImages: [] }), number: 1, quality,
      slots: [{ key: "k", state: "running", variation: { n: 1, total: 2 } }], failure: null, count: 4, onCount: vi.fn(), perPicture: { seconds: 30, measured: true },
      hold: null, makeOff: null, busy: false, onPick: vi.fn(), onMore: vi.fn(), onRetry: vi.fn(), onOpen: vi.fn(), onWords: vi.fn(), onEdit: vi.fn(), onTakes: vi.fn(), onGoShots: vi.fn(),
    };
    const html = renderToStaticMarkup(<PictureRow {...base} />);
    expect(html).toContain("Ada: words only, no picture picked");
    expect(html).toContain('aria-pressed="true" aria-label="Picture 2, in the film"');
    expect(html).toContain('aria-pressed="false" aria-label="Pick Picture 1"');
    expect(html).toContain("Picture 1 of 2");
    expect(html).toContain("All pictures and clips (2)");
    // Review M6: the words are edited on Shots; the shot editor keeps the other settings.
    expect(html).toContain(">Edit the words</button>");
    expect(html).toContain(">More settings</button>");
    expect(html).not.toContain("Edit shot");
    const text2 = renderToStaticMarkup(<PictureRow {...base} shot={shot([], { startFrom: "previous-shot" })} />);
    expect(text2).toContain("carries on from the end of the shot before");
  });
});

describe("the Clips step", () => {
  const shots = () => [
    shot([take("t1", 1, "p", null)], { id: "a", activeTake: "t1", seconds: 2 }),
    shot([take("t2", 1, "q", null)], { id: "b", activeTake: "t2", clipSize: "full", seconds: 4 }),
    shot([take("t3", 1, "r", "c", { renderPass: "draft" })], { id: "c", activeTake: "t3", clipSize: "full", seconds: 4 }),
    shot([], { id: "d" }),
  ];

  it("asks a draft and a full-size price over the shots that can take a clip", () => {
    answers.value = {};
    mount(ClipsStep, shots());
    expect(answers.asked[0]).toEqual({
      draft: { what: "more-clips", shotIds: ["a", "b", "c"], count: 1, draft: true },
      full: { what: "more-clips", shotIds: ["a", "b", "c"], count: 1, draft: false },
      size: null,
    });
  });

  it("names the draft size of the clip model Automatic uses once it is known, also before any shot has a picture", () => {
    const sized = (width: number, height: number) => ({ passes: { draft: { clipWidth: width, clipHeight: height } } }) as unknown as StoryboardEstimate;
    const said = (film: StoryboardShot[], model: string | null = null) => text(mount(ClipsStep, film, {}, null, model).tree() as ReactNode);
    const bare = [shot([], { id: "a" }), shot([], { id: "b" })];
    // Not another model's size meanwhile.
    answers.value = {};
    for (const film of [shots(), bare]) expect(said(film)).not.toContain("Draft, ");
    answers.value = { draft: sized(704, 384) };
    expect(said(shots())).toContain("Draft, 704 × 384: quick");
    // No shot can make a clip yet: asked as Overview asks, over every shot, and for the size alone.
    answers.value = { size: { ...sized(576, 320), missing: ["No video model is installed."], noModel: ["video"] } };
    expect(said(bare)).toContain("Draft, 576 × 320: quick");
    expect(answers.asked[0]).toEqual({ draft: null, full: null, size: { what: "clip", shotIds: ["a", "b"], draft: true } });
    expect(said(bare)).not.toContain("model is installed");
    // A model chosen for the film: the guide knows its size, so nothing is asked.
    answers.value = {};
    expect(said(bare, "ltx")).toContain("Draft, 640 × 352: quick");
    expect(answers.asked[0]).toEqual({ draft: null, full: null, size: null });
  });

  it("with no clip model that can run, Make is off and points at the reason on the step's card", () => {
    answers.value = { draft: { missing: ["No video model is installed."], noModel: ["video"] } as unknown as StoryboardEstimate };
    try {
      const m = mount(ClipsStep, shots());
      const make = button(m.tree(), "Make a clip for");
      const [note] = all(m.tree(), (el) => el.type === StepModelNote);
      expect(make.props.disabled).toBe(true);
      expect(make.props["aria-describedby"]).toBeTruthy();
      expect(renderToStaticMarkup(note)).toContain(`<p id="${make.props["aria-describedby"]}" role="status">No clip model is installed.`);
    } finally {
      answers.value = {};
    }
  });

  it("makes the missing clips as one run per size", async () => {
    const m = mount(ClipsStep, shots());
    (button(m.tree(), "Make a clip for the 2 shots without one").props.onClick as () => void)();
    await flush();
    expect(m.story.startBatch.mock.calls).toEqual([["clip", ["a"], false, true], ["clip", ["b"], false, false]]);
  });

  it("offers no second Make while a run works or waits to be resumed: it would make the same clips twice (ST-5)", () => {
    for (const state of ["queued", "running", "paused"]) {
      const m = mount(ClipsStep, shots(), {}, { id: "b1", state, results: [{ shotId: "a", kind: "clip", state: "queued" }] });
      expect(button(m.tree(), "Make a clip for")).toBeUndefined();
      expect(button(m.tree(), "Make it at full size")).toBeUndefined();
    }
  });

  it("switches every shot's size, or one shot's", () => {
    const m = mount(ClipsStep, shots());
    const all1 = all(m.tree(), (el) => el.type === SizeSwitch)[0].props as { value: unknown; onChange: (s: string) => void };
    expect(all1.value).toBeNull();
    all1.onChange("full");
    expect(m.story.op).toHaveBeenCalledWith("set_clip_size", { size: "full", shotIds: null });
    const row = all(m.tree(), (el) => el.type === ClipRow)[0].props as unknown as ClipRowProps;
    row.onSize("full");
    expect(m.story.op).toHaveBeenCalledWith("set_clip_size", { size: "full", shotIds: ["a"] });
  });

  it("names a draft in the film of a Full size shot, and Make at full size remakes it", () => {
    answers.value = {};
    const m = mount(ClipsStep, shots());
    const tree = m.tree();
    expect(text(tree.props.children as ReactNode)).toContain("1 shot is set to full size and has a draft in the film.");
    (button(tree, "Make it at full size").props.onClick as () => void)();
    expect(m.story.startBatch).toHaveBeenCalledWith("clip", ["c"], false, false);
  });

  it("leaves a draft out of Make at full size when the film's clip model cannot lip-sync its vocal", () => {
    answers.value = {};
    const context = LipSyncGapContext as unknown as { _currentValue: unknown };
    context._currentValue = { gap: { shotIds: ["c"], model: "Vid Plain", chosen: false, pick: null }, op: vi.fn() };
    try {
      expect(button(mount(ClipsStep, shots()).tree(), "Make it at full size")).toBeUndefined();
    } finally {
      context._currentValue = null;
    }
  });

  it("Make at full size on a draft: a new take in the film when it is picked, else a variation from its picture", () => {
    const m = mount(ClipsStep, shots());
    const row = all(m.tree(), (el) => el.type === ClipRow).find((el) => (el.props as unknown as ClipRowProps).shot.id === "c")!.props as unknown as ClipRowProps;
    row.onFull({ take: take("t3", 1, "r", "c"), number: 1, picture: 1, picked: true, fromPicked: true, size: "draft" });
    expect(m.story.startBatch).toHaveBeenLastCalledWith("clip", ["c"], false, false);
    row.onFull({ take: take("t9", 2, "r", "c"), number: 2, picture: 1, picked: false, fromPicked: true, size: "draft" });
    expect(m.story.startBatch).toHaveBeenLastCalledWith("more-clips", ["c"], false, false, { count: 1, takeId: "t9" });
    row.onMore();
    expect(m.story.startBatch).toHaveBeenLastCalledWith("more-clips", ["c"], false, false, { count: 2, takeId: "t3" });
  });

  it("names the shots that do not fit at full size and shortens them in one edit", () => {
    answers.value = {
      full: { seconds: 300, basis: "estimated", tooLong: { shots: 2, shotIds: ["b", "c"], longest: 3, width: 1280, height: 720 } } as unknown as StoryboardEstimate,
    };
    const m = mount(ClipsStep, shots());
    const tree = m.tree();
    const said = text(tree.props.children as ReactNode);
    expect(said).toContain("Shots 2, 3 do not fit this computer's memory at 1280 × 720.");
    expect(said).toContain("The longest clip that fits is 3 s. Or make them at Draft size.");
    (button(tree, "Shorten to 3 s").props.onClick as () => void)();
    expect(m.story.op).toHaveBeenCalledWith("set_lengths", { seconds: { b: 3, c: 3 } });
  });

  it("a row shows the picture it starts from, its size switch, and its clips with their sizes", () => {
    const s = shot([take("t1", 1, "p", "c", { renderPass: "draft" }), take("t2", 2, "p", "d")], { activeTake: "t1" });
    const props: ClipRowProps = {
      project: { id: "p" } as never, shot: s, number: 1, quality, slots: [], failure: null, count: 2, onCount: vi.fn(),
      perClip: { seconds: 40, measured: false }, perFullClip: { seconds: 90, measured: false }, hold: null, makeOff: null, busy: false,
      onSize: vi.fn(), onPick: vi.fn(), onMore: vi.fn(), onFull: vi.fn(), onRetry: vi.fn(), onOpen: vi.fn(), onTakes: vi.fn(), onGoPictures: vi.fn(), onEdit: vi.fn(),
    };
    const html = renderToStaticMarkup(<ClipRow {...props} />);
    expect(html).toContain("Starts from picture 1.");
    expect(html).toContain('role="radio" aria-checked="true"');
    expect(html).toContain("Clip 1 · from picture 1");
    expect(html).toContain("Make at full size");
    expect(html).toContain('title="about 1 min 30 s">Make at full size');
    expect(html).toContain("about 1 min 20 s");
    const none = renderToStaticMarkup(<ClipRow {...props} shot={shot([])} />);
    expect(none).toContain("Pick a picture for this shot first.");
  });

  it("the switch is the size of new clips, so a full-size clip under a Draft switch does not contradict it (review m5)", () => {
    const s = shot([take("t1", 1, "p", "c")], { activeTake: "t1", clipSize: "draft" });
    const props = {
      project: { id: "p" } as never, shot: s, number: 2, quality, slots: [], failure: null, count: 2, onCount: vi.fn(),
      perClip: null, perFullClip: null, hold: null, makeOff: null, busy: false,
      onSize: vi.fn(), onPick: vi.fn(), onMore: vi.fn(), onFull: vi.fn(), onRetry: vi.fn(), onOpen: vi.fn(), onTakes: vi.fn(), onGoPictures: vi.fn(), onEdit: vi.fn(),
    } as ClipRowProps;
    const html = renderToStaticMarkup(<ClipRow {...props} />);
    expect(html).toContain(">New clips<");
    expect(html).toContain('aria-label="New clips of shot 2"');
    expect(html).toContain("Full size</span>"); // the clip's own tile says the size it is
    // Made at the full size of a smaller film (D0306): its size, and the way to a full-size one.
    const label = { pass: "final", draft: false, still: null, clip: { width: 1280, height: 720 }, stillStale: false, clipStale: false, clipSize: "full", smaller: true } as const;
    const smaller = renderToStaticMarkup(<ClipRow {...props} quality={{ ...quality, takes: { [s.id]: { t1: label } } } as never} />);
    expect(smaller).toContain("1280 × 720</span>");
    expect(smaller).toContain("Make at full size");
    expect(html).not.toContain("Make at full size");
  });
});
