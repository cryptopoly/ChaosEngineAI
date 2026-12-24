/**
 * The Style and Cast steps (WP3), mounted without a DOM: what their buttons send (the candidate request with the
 * words and the count, pick, Clear the others, skip, the writer's calls and the ops they lead to), the tiles a
 * running job adds, the style picture a character is made with, and the pure rules. The translations, the API calls
 * and the picture picker's focus hook are stand-ins.
 */
import { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { StoryboardCandidate, StoryboardCandidateJob, StoryboardProject, StoryboardReference } from "../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options: Record<string, unknown> = {}) =>
      String(options.defaultValue ?? key).replace(/\{(\w+)\}/g, (match, name: string) => (name in options ? String(options[name]) : match)),
  }),
}));
vi.mock("../../../../hooks/useDialogFocus", () => ({ useDialogFocus: () => undefined }));

const api = vi.hoisted(() => ({
  jobs: [] as unknown[],
  request: vi.fn(),
  list: vi.fn(),
  get: vi.fn(),
  cancel: vi.fn(),
  price: vi.fn(),
  style: vi.fn(),
  suggest: vi.fn(),
  describe: vi.fn(),
  addReference: vi.fn(),
  upload: vi.fn(),
}));
vi.mock("../../../../api", async (original) => ({
  ...(await original<object>()),
  requestStoryboardCandidates: api.request,
  uploadStoryboardPicture: api.upload,
  runStoryboardOp: api.addReference,
}));
vi.mock("../style/candidatesApi", () => ({
  listCandidateJobs: api.list,
  getCandidateJob: api.get,
  cancelCandidateJob: api.cancel,
  priceCandidates: api.price,
  writeStyleWords: api.style,
  suggestCharacters: api.suggest,
  describeReference: api.describe,
}));

import { mountHook } from "../../__tests__/hookRunner";
import { createTypedWords } from "../../typedWords";
import type { UseStoryboardResult } from "../../useStoryboard";
import { CastStep } from "../CastStep";
import { RefCard } from "../cast/RefCard";
import type { FlowStepProps } from "../stepProps";
import { StyleStep } from "../StyleStep";
import { MediaViewer } from "../../MediaViewer";
import { PaletteSwatches } from "../../PaletteSwatches";
import { StyleUseField } from "../../StyleUseField";
import { Callout, CandidateTiles, CountChips, TimeLine, WriterButton } from "../style/FlowParts";
import { activeJobFor, formatSeconds, inUseImage, pendingCount, pickedOf, roomFor, stylePicture, timeFacts } from "../style/flowRefsLogic";
import { usePictureDrop } from "../style/usePictureDrop";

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

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

function candidate(id: string, extra: Partial<StoryboardCandidate> = {}): StoryboardCandidate {
  return { id, path: `media/refs/r/${id}.png`, hash: "a".repeat(64), seed: 7, model: "FLUX 3 Klein", seconds: 15, createdAt: 1, ...extra };
}

function ref(id: string, extra: Partial<StoryboardReference> = {}): StoryboardReference {
  return { id, name: "", description: "", images: [], palette: [], candidates: [], picked: null, prompt: "", ...extra };
}

function project(extra: Partial<StoryboardProject["references"]> = {}, flow: StoryboardProject["flow"] = undefined): StoryboardProject {
  return {
    schemaVersion: 4, revision: 3, id: "0123456789abcdef", name: "Trailer", createdAt: 0,
    defaults: { width: 1920, height: 1080, fps: 24, imageModel: null, videoModel: null, voice: null, exportPreset: "16:9", resolution: "1080p" },
    references: { characters: [], places: [], styles: [], ...extra }, shots: [], audio: [], captions: [], batches: [],
    undoStack: [], redoStack: [], ...(flow ? { flow } : {}),
  } as unknown as StoryboardProject;
}

/** The project's changes; typed words go through the same `op`, and a style they make is there after it. */
function story(p: StoryboardProject = project()) {
  const op = vi.fn(async (..._edit: unknown[]) => true);
  const typed = createTypedWords({
    projectId: "", failure: () => ({ kind: null, reason: null }), read: async () => p,
    send: async (build) => {
      const edit = build(p);
      if (!edit || !(await op(...edit))) return null;
      return edit[0] === "add_reference" ? { ...p, revision: p.revision + 1, references: { ...p.references, styles: [ref("r_style", { description: edit[1].description })] } } : p;
    },
  });
  typed.see(p);
  return {
    op,
    typed,
    reload: vi.fn(async () => undefined),
    call: vi.fn(async (run: (id: string, revision: number) => Promise<unknown>) => {
      await run("0123456789abcdef", 3);
      return true;
    }),
    busy: false,
  };
}

function job(extra: Partial<StoryboardCandidateJob> = {}): StoryboardCandidateJob {
  return {
    id: "cj_1", projectId: "0123456789abcdef", refId: "r_style", kind: "style", count: 4, prompt: "wood", model: "klein",
    references: [], state: "running", made: [], error: null, createdAt: 1, finishedAt: null, ...extra,
  };
}

function mountStep(Step: (props: FlowStepProps) => ReactNode, p: StoryboardProject, s = story(p)) {
  const onTab = vi.fn();
  const props = { story: s as unknown as UseStoryboardResult, project: p, deps: { imageGallery: [] }, onTab } as unknown as FlowStepProps;
  const mounted = mountHook(() => Step(props) as El);
  const tree = () => mounted.now;
  return {
    story: s,
    onTab,
    rerender: () => mounted.rerender(),
    root: () => tree().props,
    button: (label: string) =>
      all(tree(), (el) => el.type === "button" && text(el.props.children as ReactNode).trim() === label)[0]?.props as
        { onClick: () => void; disabled?: boolean } | undefined,
    find: (type: unknown) => all(tree(), (el) => el.type === type),
    text: () => text(tree() as ReactNode),
    textarea: () => all(tree(), (el) => el.type === "textarea")[0]?.props as { value: string; onChange: (e: unknown) => void; onBlur: () => void },
  };
}

beforeEach(() => {
  vi.stubGlobal("document", new EventTarget());
  vi.stubGlobal("window", new EventTarget());
  for (const fn of [api.request, api.list, api.get, api.cancel, api.price, api.style, api.suggest, api.describe, api.addReference, api.upload]) fn.mockReset();
  api.list.mockResolvedValue([]);
  api.price.mockResolvedValue({ count: 4, model: "klein", modelName: "FLUX 3 Klein", width: 1024, height: 576, references: [], note: null,
    estimate: { seconds: 60, perPicture: 15, basis: "estimated" } });
  api.request.mockResolvedValue({ job: job({ state: "queued" }) });
  api.get.mockResolvedValue(job());
});

describe("the Style step", () => {
  it("starts with no style: Make waits for words, and the writer writes them into a new style", async () => {
    api.style.mockResolvedValue({ text: "Carved wood puppets, amber light.", model: "Qwen", seconds: 3 });
    const step = mountStep(StyleStep, project());
    expect(step.button("Make 4 pictures")!.disabled).toBe(true);
    expect(step.text()).toContain("No style pictures yet. Write the style in words, then make 4.");
    (step.find(WriterButton)[0].props as { onClick: () => void }).onClick();
    await flush();
    await flush();
    expect(api.style).toHaveBeenCalledWith("0123456789abcdef");
    expect(step.story.op).toHaveBeenCalledWith("add_reference", { kind: "style", name: "", description: "Carved wood puppets, amber light." });
    expect(step.textarea().value).toBe("Carved wood puppets, amber light.");
  });

  it("Make right after typing makes one style with the words, then its pictures", async () => {
    const step = mountStep(StyleStep, project());
    step.textarea().onChange({ target: { value: "wood and moss" } });
    await flush();
    step.textarea().onBlur();
    step.button("Make 4 pictures")!.onClick();
    await flush();
    await flush();
    expect(step.story.op.mock.calls).toEqual([["add_reference", { kind: "style", name: "", description: "wood and moss" }]]);
    expect(api.addReference).not.toHaveBeenCalled();
    expect(api.request).toHaveBeenCalledWith("0123456789abcdef", { refId: "r_style", count: 4, prompt: "wood and moss" });
  });

  it("a double click on Make asks for the pictures once", async () => {
    const step = mountStep(StyleStep, project());
    step.textarea().onChange({ target: { value: "wood and moss" } });
    await flush();
    step.textarea().onBlur();
    const make = step.button("Make 4 pictures")!;
    make.onClick();
    make.onClick();
    await flush();
    await flush();
    expect(step.story.op).toHaveBeenCalledTimes(1);
    expect(api.request).toHaveBeenCalledTimes(1);
  });

  it("two pictures dropped one after the other make one style, before there is one", async () => {
    let answer: (value: unknown) => void = () => undefined;
    api.upload.mockResolvedValueOnce({ handle: "upload:one.png" }).mockResolvedValueOnce({ handle: "upload:two.png" });
    api.addReference.mockImplementation(() => new Promise((resolve) => { answer = resolve; }));
    const step = mountStep(StyleStep, project());
    const drop = () => (step.root().onDrop as (event: unknown) => void)({
      preventDefault: vi.fn(), stopPropagation: vi.fn(), dataTransfer: { files: [new File(["x"], "own.png", { type: "image/png" })] },
    });
    drop();
    drop();
    await flush();
    answer({ project: project({ styles: [ref("r_new")] }) });
    await flush();
    await flush();
    expect(api.addReference).toHaveBeenCalledTimes(1);
    expect(step.story.op.mock.calls).toEqual(["one", "two"].map((name) => ["add_own_candidate", { refId: "r_new", source: `upload:${name}.png` }]));
  });

  it("makes N pictures from the words, then N more; the count chips change N", async () => {
    const style = ref("r_style", { description: "wood and moss" });
    const step = mountStep(StyleStep, project({ styles: [style] }));
    await flush();
    expect(step.button("Make 4 pictures")!.disabled).toBe(false);
    (step.find(CountChips)[0].props as { onChange: (n: number) => void }).onChange(8);
    await flush();
    step.button("Make 8 pictures")!.onClick();
    await flush();
    await flush();
    expect(api.request).toHaveBeenCalledWith("0123456789abcdef", { refId: "r_style", count: 8, prompt: "wood and moss" });
    expect(api.price).toHaveBeenLastCalledWith("0123456789abcdef", "r_style", 8);
    expect((step.find(TimeLine)[0].props as { estimate: unknown }).estimate).toEqual({ seconds: 60, perPicture: 15, basis: "estimated" });
  });

  it("shows the candidates, picks one, un-picks it and clears the others", async () => {
    const style = ref("r_style", { description: "wood", candidates: [candidate("c1"), candidate("c2")], picked: "c2",
      images: [{ path: "media/refs/r/c2.png", hash: null }] });
    const step = mountStep(StyleStep, project({ styles: [style] }));
    await flush();
    const tiles = step.find(CandidateTiles)[0].props as { candidates: StoryboardCandidate[]; picked: string; onPick: (id: string | null) => void; aspect: string };
    expect(tiles.candidates.map((c) => c.id)).toEqual(["c1", "c2"]);
    expect([tiles.picked, tiles.aspect]).toEqual(["c2", "1920 / 1080"]);
    expect(step.text()).toContain("2 made. Picked: picture 2");
    expect(step.button("Make 4 more")).toBeDefined();
    tiles.onPick("c1");
    expect(step.story.op).toHaveBeenCalledWith("pick_candidate", { refId: "r_style", candidateId: "c1" });
    tiles.onPick(null);
    expect(step.story.op).toHaveBeenCalledWith("pick_candidate", { refId: "r_style", candidateId: null });
    step.button("Clear the others")!.onClick();
    expect(step.story.op).toHaveBeenCalledWith("discard_candidates", { refId: "r_style" });
  });

  it("follows a running job: its pictures still to come show as Making tiles, and Stop cancels it", async () => {
    api.list.mockResolvedValue([job({ made: ["c1"] })]);
    const style = ref("r_style", { description: "wood", candidates: [candidate("c1")] });
    const step = mountStep(StyleStep, project({ styles: [style] }));
    await flush();
    await flush();
    expect((step.find(CandidateTiles)[0].props as { pending: number }).pending).toBe(3);
    expect(step.button("Make 4 more")!.disabled).toBe(true);
    step.button("Stop making")!.onClick();
    await flush();
    expect(api.cancel).toHaveBeenCalledWith("0123456789abcdef", "cj_1");
  });

  it("may be skipped", async () => {
    const step = mountStep(StyleStep, project());
    step.button("Go on without a style picture")!.onClick();
    await flush();
    expect(step.story.op).toHaveBeenCalledWith("set_flow", { styleSkipped: true });
    expect(step.onTab).toHaveBeenCalledWith("cast");
  });
});

describe("the Cast step", () => {
  it("adds the writer's characters in one op, adds one by hand, or goes on without", async () => {
    api.suggest.mockResolvedValue({ model: "Qwen", characters: [{ name: "Elara", description: "young elf", inEveryShot: true }] });
    const step = mountStep(CastStep, project());
    expect(step.text()).toContain("No characters yet.");
    (step.find(WriterButton)[0].props as { onClick: () => void }).onClick();
    await flush();
    await flush();
    expect(step.story.op).toHaveBeenCalledWith("add_characters", { characters: [{ name: "Elara", description: "young elf", inEveryShot: true }] });
    step.button("Add a character")!.onClick();
    expect(step.story.op).toHaveBeenCalledWith("add_reference", { kind: "character", name: "" });
    step.button("Go on without characters")!.onClick();
    expect(step.story.op).toHaveBeenCalledWith("set_flow", { castSkipped: true });
    step.button("Add a place")!.onClick();
    expect(step.story.op).toHaveBeenCalledWith("add_reference", { kind: "place", name: "" });
  });

  it("gives the one bright Make to the first character the film waits for, and names one in no shot (review M4, M5)", () => {
    const shotWith = (id: string, refs: string[]) => ({ id, title: "", stillPrompt: "", motionPrompt: "", referenceImages: refs, castOut: [], takes: [] });
    const withShots = {
      ...project({ characters: [ref("r_a", { name: "Mara", images: [{ path: "m.png", hash: "h" }] }), ref("r_b", { name: "Theo" }), ref("r_c", { name: "Skipper" })] }),
      shots: [shotWith("s1", ["r_a", "r_b"])],
    } as unknown as StoryboardProject;
    const cards = mountStep(CastStep, withShots).find(RefCard).map((el) => el.props as { primary: boolean; inNoShot: boolean });
    expect(cards.map((c) => c.primary)).toEqual([false, true, false]);
    expect(cards.map((c) => c.inNoShot)).toEqual([false, false, true]);
    // Before the shots are written, every character counts: the first without a picture has the bright Make.
    const before = mountStep(CastStep, project({ characters: [ref("r_b", { name: "Theo" }), ref("r_c", { name: "Skipper" })] })).find(RefCard);
    expect(before.map((el) => (el.props as { primary: boolean; inNoShot: boolean }).primary)).toEqual([true, false]);
    expect(before.map((el) => (el.props as { inNoShot: boolean }).inNoShot)).toEqual([false, false]);
  });

  it("a card in no shot says so beside Remove; a card that is not the first keeps a quiet Make", () => {
    const s = story() as unknown as UseStoryboardResult;
    const skipper = ref("r_c", { name: "Skipper", description: "an old sailor" });
    const html = renderToStaticMarkup(mountHook(() => RefCard({ story: s, project: project({ characters: [skipper] }), reference: skipper, kind: "character", onOwnPicture: vi.fn(), inNoShot: true }) as El).now);
    expect(html).toContain("Skipper is in none of the shots, so the film does not wait for this picture.");
    expect(html).toMatch(/class="secondary-button"[^>]*><svg[^]*?Make 4 pictures/);
    const first = renderToStaticMarkup(mountHook(() => RefCard({ story: s, project: project({ characters: [skipper] }), reference: skipper, kind: "character", onOwnPicture: vi.fn(), primary: true }) as El).now);
    expect(first).toMatch(/class="primary-button"[^>]*><svg/);
    expect(first).not.toContain("in none of the shots");
  });

  it("shows one card per character and place", () => {
    const step = mountStep(CastStep, project({ characters: [ref("r_a", { name: "Elara" }), ref("r_b")], places: [ref("r_p")] }));
    expect(step.find(RefCard).map((el) => (el.props as { kind: string }).kind)).toEqual(["character", "character", "place"]);
  });
});

describe("a character card", () => {
  function mountCard(p: StoryboardProject, reference: StoryboardReference, s = story(p)) {
    const mounted = mountHook(() => RefCard({ story: s as unknown as UseStoryboardResult, project: p, reference, kind: "character", onOwnPicture: vi.fn() }) as El);
    return {
      story: s,
      find: (type: unknown) => all(mounted.now, (el) => el.type === type),
      button: (label: string) =>
        all(mounted.now, (el) => el.type === "button" && text(el.props.children as ReactNode).trim() === label)[0]?.props as { onClick: () => void; disabled?: boolean },
      text: () => text(mounted.now as ReactNode),
    };
  }

  it("says in the page's own words that the model takes no reference pictures", async () => {
    api.price.mockResolvedValue({ count: 4, model: "m", modelName: "Fast One", width: 1024, height: 576, references: [], estimate: null,
      note: "Written by the backend", noteSay: { key: "styleInWords", model: "Fast One" } });
    const elara = ref("r_e", { name: "Elara", description: "young elf" });
    const card = mountCard(project({ characters: [elara] }), elara);
    await flush();
    await flush();
    expect(card.text()).toContain("Fast One takes no reference pictures");
    expect(card.text()).not.toContain("Written by the backend");
  });

  it("is made with the picked style picture and sends its look as the words", async () => {
    const elara = ref("r_e", { name: "Elara", description: "young elf, green eyes" });
    const style = ref("r_style", { images: [{ path: "media/refs/r_style/c2.png", hash: "h" }] });
    const card = mountCard(project({ styles: [style], characters: [elara] }), elara);
    expect(card.text()).toContain("Made with");
    expect(card.text()).not.toContain("No style picked");
    // How many is the same chips as on Style (review m13).
    expect(card.find(CountChips)).toHaveLength(1);
    expect(card.find("select")).toHaveLength(0);
    card.button("Make 4 pictures").onClick();
    await flush();
    await flush();
    expect(api.request).toHaveBeenCalledWith("0123456789abcdef", { refId: "r_e", count: 4, prompt: "young elf, green eyes" });
  });

  it("a double click on Make asks for the pictures once", async () => {
    const elara = ref("r_e", { name: "Elara", description: "young elf, green eyes" });
    const card = mountCard(project({ characters: [elara] }), elara);
    const make = card.button("Make 4 pictures");
    make.onClick();
    make.onClick();
    await flush();
    await flush();
    expect(api.request).toHaveBeenCalledTimes(1);
  });

  it("warns when no style is picked, and Describe writes the look", async () => {
    api.describe.mockResolvedValue({ text: "A young elf puppet, silver hair.", model: "Qwen", seconds: 2 });
    const elara = ref("r_e", { name: "Elara" });
    const card = mountCard(project({ characters: [elara] }), elara);
    expect(card.text()).toContain("No style picked");
    expect(card.button("Make 4 pictures").disabled).toBe(true);
    (card.find(WriterButton)[0].props as { onClick: () => void }).onClick();
    await flush();
    await flush();
    expect(api.describe).toHaveBeenCalledWith("0123456789abcdef", "r_e", "Elara");
    expect(card.story.op).toHaveBeenCalledWith("edit_reference", { refId: "r_e", description: "A young elf puppet, silver hair." });
  });

  it("picks a portrait tile", () => {
    const elara = ref("r_e", { name: "Elara", description: "elf", candidates: [candidate("c1")] });
    const card = mountCard(project({ characters: [elara] }), elara);
    const tiles = card.find(CandidateTiles)[0].props as { portrait: boolean; label: (i: number) => string; onPick: (id: string) => void };
    expect(tiles.portrait).toBe(true);
    expect(tiles.label(0)).toBe("Elara 1");
    tiles.onPick("c1");
    expect(card.story.op).toHaveBeenCalledWith("pick_candidate", { refId: "r_e", candidateId: "c1" });
    expect(card.text()).toContain("Pick one. If none is right, change the words and make more.");
  });
});

describe("pictures large, in use, dropped and pasted; the palette", () => {
  it("opens any tile large, with an in-use picture that is no candidate first", async () => {
    const mounted = mountHook(() => CandidateTiles({
      projectId: "0123456789abcdef", candidates: [candidate("c1"), candidate("c2")], picked: null, pending: 0,
      inUse: { path: "media/shots/s1/still.png", hash: "h" }, label: (i) => `Elara ${i + 1}`, onPick: vi.fn(),
    }) as El);
    const opens = all(mounted.now, (el) => el.props.className === "flow-tile__open");
    expect(opens.map((el) => el.props["aria-label"])).toEqual(["Open In the film large", "Open Elara 1 large", "Open Elara 2 large"]);
    (opens[2].props as { onClick: () => void }).onClick();
    await flush();
    const viewer = all(mounted.now, (el) => el.type === MediaViewer)[0].props as { start: number; items: { rel: string; label: string }[] };
    expect(viewer.start).toBe(2);
    expect(viewer.items.map((item) => item.label)).toEqual(["In the film", "Elara 1", "Elara 2"]);
    expect(inUseImage(ref("r", { images: [{ path: "media/refs/r/c1.png", hash: "h" }], candidates: [candidate("c1", { path: "media/refs/r/c1.png" })] }))).toBeNull();
  });

  it("adds a dropped or pasted picture as your own, and leaves text pasted into a field alone", async () => {
    api.upload.mockResolvedValue({ handle: "upload:abc", bytes: 10 });
    const add = vi.fn(async () => true);
    const drop = mountHook(() => usePictureDrop(2, add));
    const png = new File([new Uint8Array([1])], "front.png", { type: "image/png" });
    const event = (extra: Record<string, unknown>) => ({ preventDefault: vi.fn(), stopPropagation: vi.fn(), target: { matches: () => false }, ...extra });
    drop.now.props.onDrop(event({ dataTransfer: { files: [png, new File(["x"], "notes.txt", { type: "text/plain" })] } }) as never);
    await flush();
    expect(api.upload).toHaveBeenCalledTimes(1);
    expect(add).toHaveBeenCalledWith("upload:abc");
    const inField = event({ target: { matches: () => true }, clipboardData: { files: [png] } });
    drop.now.props.onPaste(inField as never);
    expect(inField.preventDefault).not.toHaveBeenCalled();
    drop.now.props.onPaste(event({ clipboardData: { files: [png] } }) as never);
    await flush();
    expect(add).toHaveBeenCalledTimes(2);
  });

  it("shows the picked style's colours, each removable, and how shots use the style", async () => {
    const style = ref("r_style", { description: "wood", candidates: [candidate("c1")], picked: "c1", palette: ["#112233", "#445566"],
      images: [{ path: "media/refs/r/c1.png", hash: "a".repeat(64) }] });
    const step = mountStep(StyleStep, project({ styles: [style] }));
    await flush();
    const swatches = step.find(PaletteSwatches)[0].props as { colours: string[]; onRemove: (i: number) => void };
    expect(swatches.colours).toEqual(["#112233", "#445566"]);
    swatches.onRemove(0);
    expect(step.story.op).toHaveBeenCalledWith("edit_reference", { refId: "r_style", palette: ["#445566"] });
    expect(step.find(StyleUseField)).toHaveLength(1);
  });
});

describe("the time line with no picture model (review m16)", () => {
  it("says that none is installed instead of a time", async () => {
    const { renderToStaticMarkup } = await import("react-dom/server");
    const html = renderToStaticMarkup(<TimeLine estimate={null} count={4} missing={["No image model is installed. Install one under Images > Models to make pictures."]} />);
    expect(html).toContain("No picture model is installed. Get one under Images &gt; Models.");
    expect(html).not.toContain("no time known");
  });

  it("Make is off on Style and Cast while no picture model can run, and points at the reason beside it", async () => {
    const { renderToStaticMarkup } = await import("react-dom/server");
    const engineMissing = { engine: "mflux", message: "mflux is not installed.", installable: true, downloadGb: null, diskGb: null };
    const style = ref("r_style", { description: "wood" });
    const elara = ref("r_elara", { name: "Elara", description: "a girl" });
    const card = (brief: boolean) => mountStep(((props: FlowStepProps) => RefCard({
      ...props, reference: elara, kind: "character", noWriter: null, primary: true, brief, onOwnPicture: vi.fn(),
    } as unknown as Parameters<typeof RefCard>[0])) as never, project({ characters: [elara] }));
    for (const why of [{ missing: ["Klein is downloaded."], waiting: { id: "k", name: "Klein", engineMissing } }, { missing: ["No image model is installed."], waiting: null }]) {
      api.price.mockResolvedValue({ count: 4, model: null, modelName: null, width: null, height: null, references: [], note: null, estimate: null, ...why });
      // The cards after the first say it in a few words, and their Make points at those.
      const steps = [mountStep(StyleStep, project({ styles: [style] })), card(false), card(true)];
      await flush();
      for (const step of steps) {
        const make = step.button("Make 4 pictures") as unknown as { disabled: boolean; "aria-describedby": string };
        expect(make.disabled).toBe(true);
        const [line] = step.find(TimeLine);
        expect(renderToStaticMarkup(line)).toContain(`<span id="${make["aria-describedby"]}"`);
      }
    }
  });
});

describe("the rules", () => {
  it("reads picks, room, pending tiles, the style picture and times", () => {
    const style = ref("r_s", { candidates: [candidate("c1")], picked: "c1", images: [{ path: "media/refs/r_s/c1.png", hash: "h" }] });
    expect(pickedOf(style)?.id).toBe("c1");
    expect(pickedOf(ref("x"))).toBeNull();
    expect(roomFor(style)).toBe(39);
    expect(pendingCount(job({ made: ["a"] }))).toBe(3);
    expect(pendingCount(job({ state: "done", made: ["a"] }))).toBe(0);
    expect(stylePicture(project({ styles: [ref("empty"), style] }))).toEqual({ path: "media/refs/r_s/c1.png", hash: "h" });
    expect(stylePicture(project())).toBeNull();
    expect([formatSeconds(45), formatSeconds(120), formatSeconds(130)]).toEqual(["45 s", "2 min", "2 min 10 s"]);
    expect(timeFacts({ seconds: 90, perPicture: 22.5, basis: "measured" })).toEqual({ time: "1 min 30 s", measured: true });
    expect(timeFacts(null)).toBeNull();
    expect(activeJobFor([job({ id: "a" }), job({ id: "b", state: "done" }), job({ id: "c", refId: "other" })], "r_style")?.id).toBe("a");
  });
});

describe("a picture model that is on the disk and not used", () => {
  const waiting = { id: "org/klein", name: "Klein", engineMissing: { engine: "mflux", name: "mflux", installable: true, downloadGb: 1.3, message: "" } };
  const noModel = { count: 4, model: null, modelName: null, width: null, height: null, references: [], note: null, estimate: null,
    missing: ["Klein is downloaded."], waiting };
  const style = ref("r_style", { description: "wood" });
  const elara = ref("r_e", { name: "Elara", description: "young elf" });
  // One story per mount: a new one on every drawing has new typed words, which draw the step again without end.
  const steps = {
    Style: () => {
      const film = project({ styles: [style] });
      const s = story(film) as unknown as UseStoryboardResult;
      return mountHook(() => StyleStep({ story: s, project: film, deps: { imageGallery: [] }, onTab: vi.fn() } as unknown as FlowStepProps) as El);
    },
    Cast: () => {
      const film = project({ characters: [elara] });
      const s = story(film) as unknown as UseStoryboardResult;
      return mountHook(() => RefCard({ story: s, project: film, reference: elara, kind: "character", onOwnPicture: vi.fn() }) as El);
    },
  };
  const make = (step: { now: El }) =>
    all(step.now, (el) => el.type === "button" && text(el.props.children as ReactNode).trim() === "Make 4 pictures")[0].props as { onClick: () => void; disabled: boolean };
  const errors = (step: { now: El }) => all(step.now, (el) => el.type === Callout && el.props.tone === "error").map((el) => text(el.props.children as ReactNode));

  it.each(["Style", "Cast"] as const)("%s keeps Make off while its model waits", async (name) => {
    api.price.mockResolvedValue(noModel);
    const step = steps[name]();
    await flush();
    expect(make(step).disabled).toBe(true);
    expect((all(step.now, (el) => el.type === TimeLine)[0].props as { waiting: unknown }).waiting).toBe(waiting);
  });

  it.each(["Style", "Cast"] as const)("%s reads the price again after a refusal, and says the reason once, there", async (name) => {
    const step = steps[name]();
    await flush();
    expect(make(step).disabled).toBe(false); // the engine was there when the step opened
    api.price.mockResolvedValue(noModel);
    api.request.mockRejectedValue(new Error("Klein is downloaded. It needs the mflux engine, which is not installed."));
    make(step).onClick();
    await flush();
    await flush();
    expect(api.price).toHaveBeenCalledTimes(2);
    expect(make(step).disabled).toBe(true);
    expect((all(step.now, (el) => el.type === TimeLine)[0].props as { waiting: unknown }).waiting).toBe(waiting);
    expect(errors(step)).toEqual([]);
  });

  it.each(["Style", "Cast"] as const)("%s shows any other refusal as it came", async (name) => {
    const step = steps[name]();
    await flush();
    api.request.mockRejectedValue(new Error("The disk is full."));
    make(step).onClick();
    await flush();
    await flush();
    expect(errors(step)).toEqual(["The disk is full."]);
  });
});
