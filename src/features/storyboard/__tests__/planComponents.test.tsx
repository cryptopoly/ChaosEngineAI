import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { StoryboardProject, StoryboardShot } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

// Counted, so a hook that runs only after an early return shows: every render must make the same calls.
const leadHoldCalls = vi.hoisted(() => ({ n: 0 }));
vi.mock("../lead/LeadHold", async (original) => {
  const real = await original<typeof import("../lead/LeadHold")>();
  return { ...real, useLeadHold: () => { leadHoldCalls.n += 1; return real.useLeadHold(); } };
});

// The Variations panel is its own work package: stand-ins show what the Shots page hands it.
vi.mock("../variations", async () => {
  const { createElement } = await import("react");
  return {
    ShotVariations: () => null,
    VariationsButton: (props: { shot: StoryboardShot; onOpen: () => void }) =>
      createElement("button", { type: "button", "data-variations-of": props.shot.id }, "Variations"),
    MoreVariationsDialog: () => null,
    takeGroups: () => [],
  };
});

import { BrandKitPanel } from "../BrandKitPanel";
import { LeadHoldProvider } from "../lead/LeadHold";
import { PlanModelBar } from "../PlanModelBar";
import { PlanProposal } from "../PlanProposal";
import { PlanShotRow } from "../PlanShotRow";
import { PlanTab } from "../PlanTab";
import { ReferenceCard } from "../ReferenceCard";
import type { UseStoryboardResult } from "../useStoryboard";

const noop = () => undefined;

function shot(id: string, extra: Partial<StoryboardShot> = {}): StoryboardShot {
  return {
    id, order: 0, title: "", status: "idle", stillPrompt: "", motionPrompt: "", referenceImages: [],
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

const proposal = {
  model: "Qwen3.8-27B", seconds: 41.2, sawPictures: false, note: "A slow morning ritual.",
  shots: [
    { title: "Steam", stillPrompt: "A teapot on a counter", motionPrompt: "steam rises", seconds: 6 },
    { title: "Pour", stillPrompt: "Tea poured into a cup", motionPrompt: "", seconds: 8 },
  ],
};

afterEach(() => vi.unstubAllGlobals());

describe("Plan tab parts (S8)", () => {
  it("offers to load a chat model when none is loaded", () => {
    const html = renderToStaticMarkup(
      <PlanModelBar chatModel={null} known choices={[{ key: "a", label: "Qwen3.8-27B", detail: "MLX 4-bit" }]} loading={false} onLoad={noop} />,
    );
    expect(html).toContain("No chat model is loaded.");
    expect(html).toContain("Qwen3.8-27B · MLX 4-bit");
    expect(html).toMatch(/class="primary-button">Load</);
    const none = renderToStaticMarkup(<PlanModelBar chatModel={null} known choices={[]} loading={false} onLoad={noop} />);
    expect(none).toContain("No chat model is installed yet.");
    const checking = renderToStaticMarkup(<PlanModelBar chatModel={null} known={false} choices={[]} loading={false} />);
    expect(checking).toContain("Checking the chat model");
  });

  it("calls the same hooks while the chat model is being checked as after (the Board and Shots open on that render)", () => {
    const calls = (known: boolean) => {
      leadHoldCalls.n = 0;
      renderToStaticMarkup(<PlanModelBar chatModel={null} known={known} choices={[]} loading={false} />);
      return leadHoldCalls.n;
    };
    expect(calls(false)).toBe(calls(true));
  });

  it("names the loaded model and whether it reads pictures", () => {
    const html = renderToStaticMarkup(
      <PlanModelBar chatModel={{ name: "Gemma 4", ref: "g", vision: true }} known choices={[]} loading={false} />,
    );
    expect(html).toContain("Planning with Gemma 4");
    expect(html).toContain("reads your pictures");
  });

  it("shows a proposal with its length against the aim and one Use button on an empty project", () => {
    const html = renderToStaticMarkup(
      <PlanProposal proposal={proposal} project={project()} target={15} busy={false} onUse={noop} onAgain={noop} onDiscard={noop} />,
    );
    expect(html).toContain("2 shots · 14 s");
    expect(html).toContain("About 15 s, as asked");
    expect(html).toContain("Use these 2 shots");
    expect(html).not.toContain("Replace the shots");
    expect(html).toContain("Proposed by Qwen3.8-27B in 41 s");
    expect(html).toContain("A slow morning ritual.");
  });

  it("offers Add after and Replace on a project with shots, and holds Replace while a shot is locked", () => {
    const html = renderToStaticMarkup(
      <PlanProposal proposal={proposal} project={project({ shots: [shot("a"), shot("b", { locked: true })] })} target={60} busy={false} onUse={noop} onAgain={noop} onDiscard={noop} />,
    );
    expect(html).toContain("Add after the 2 shots");
    expect(html).toMatch(/disabled=""[^>]*>Replace the shots/);
    expect(html).toContain("1 shot is locked, so Replace is off.");
    expect(html).toContain("Shorter than the 60 s asked");
  });

  it("offers Fill to the asked length when the shots are short, and says the memory cap", () => {
    const short = { ...proposal, shotCap: 4, capReason: "memory" as const };
    const html = renderToStaticMarkup(
      <PlanProposal proposal={short} project={project()} target={60} busy={false} onUse={noop} onAgain={noop} onDiscard={noop} onFill={noop} />,
    );
    expect(html).toContain("Fill to 60 s");
    expect(html).toContain("Shots are up to 4 s: a longer clip does not fit this computer&#x27;s memory at the film&#x27;s size.");
    // Within 10 % of the length, or no Fill handler (the lead's card): no button.
    expect(renderToStaticMarkup(
      <PlanProposal proposal={proposal} project={project()} target={15} busy={false} onUse={noop} onAgain={noop} onDiscard={noop} onFill={noop} />,
    )).not.toContain("Fill to");
    expect(renderToStaticMarkup(
      <PlanProposal proposal={short} project={project()} target={60} busy={false} onUse={noop} onAgain={noop} onDiscard={noop} />,
    )).not.toContain("Fill to");
  });

  it("edits a shot in place and says how the style went in", () => {
    const p = project();
    const s = shot("a", {
      title: "Steam", stillPrompt: "A teapot", motionPrompt: "steam rises", seconds: 6,
      takes: [{ id: "t", still: "media/a/t/still.png", clip: null, hashes: {}, settings: { style: "words" }, measuredSeconds: null, createdAt: 0, origin: "batch", basis: null }],
      activeTake: "t",
    });
    const html = renderToStaticMarkup(<PlanShotRow story={story(p)} projectId={p.id} shot={s} number={3} canAsk onModelMissing={noop} />);
    expect(html).toContain('value="Steam"');
    expect(html).toContain('aria-label="Picture prompt of shot 3"');
    expect(html).toContain("Style as words");
    expect(html).toContain("Rework with the model");
    expect(html).toContain('aria-expanded="false"');
  });

  it("shows the shot list kept with the project, so the one waiting on Overview is here too", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => undefined)));
    const p = project({ plan: { brief: "A tea shop advert", filmSeconds: 14 }, proposal });
    const html = renderToStaticMarkup(<PlanTab story={story(p)} project={p} imageGallery={[]} chat={{}} onTab={noop} />);
    expect(html).toContain("Proposed by Qwen3.8-27B in 41 s");
    expect(html).toContain("A teapot on a counter");
    expect(html).toContain("Use these 2 shots");
    const none = project({ plan: { brief: "A tea shop advert", filmSeconds: 14 } });
    expect(renderToStaticMarkup(<PlanTab story={story(none)} project={none} imageGallery={[]} chat={{}} onTab={noop} />)).not.toContain("Proposed by");
  });

  it("renders the whole tab while the status loads", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => undefined)));
    const p = project({ plan: { brief: "A tea shop advert", filmSeconds: 60 }, shots: [shot("a", { title: "Steam" })] });
    const html = renderToStaticMarkup(
      <PlanTab story={story(p)} project={p} imageGallery={[]} chat={{}} onTab={noop} leadCard={<section className="lead-card">Project lead</section>} />,
    );
    expect(html).toContain("Checking the chat model");
    expect(html).toContain("A tea shop advert");
    expect(html).toMatch(/aria-pressed="true"[^>]*>1 min</);
    expect(html).toContain("Propose new shots");
    // D0230: one conversation per film. The Direction chat is gone; the small lead card is in its place.
    expect(html).not.toContain("plan-chat__line");
    expect(html).not.toContain(">Direction<");
    expect(html).toContain("lead-card");
    expect(html).toContain("Make them on Drafts");
  });
});

describe("Shots page: each shot shown with its take (shot variations)", () => {
  const take = (id: string, clip: string | null) => ({
    id, still: `media/a/${id}/still.png`, clip, hashes: { still: `${id}s`, ...(clip ? { clip: `${id}c` } : {}) }, settings: {},
    measuredSeconds: null, createdAt: 0, origin: "batch" as const, basis: null,
  });

  it("shows the take in use (opening large), the take count and Variations once the shot has a take", () => {
    const p = project();
    const s = shot("a", { title: "Steam", takes: [take("t1", "media/a/t1/clip.mp4"), take("t2", null)], activeTake: "t1" });
    const html = renderToStaticMarkup(<PlanShotRow story={story(p)} projectId={p.id} shot={s} number={3} canAsk onModelMissing={noop} onVariations={noop} />);
    expect(html).toMatch(/<button type="button" class="open-large plan-shot__picture" aria-label="Open shot 3 large"/);
    // The take in use has a clip: its picture shows with a play mark, and opening it plays the clip.
    expect(html).toContain("plan-shot__play");
    expect(html).toContain("2 takes");
    expect(html).toContain('data-variations-of="a"');
    // The picture column comes before the text, so a phone puts it above.
    expect(html.indexOf("plan-shot__media")).toBeLessThan(html.indexOf("plan-shot__main"));
    const still = renderToStaticMarkup(
      <PlanShotRow story={story(p)} projectId={p.id} shot={{ ...s, activeTake: "t2" }} number={3} canAsk onModelMissing={noop} onVariations={noop} />,
    );
    expect(still).toContain('aria-label="Open shot 3 large"');
    expect(still).not.toContain("plan-shot__play");
  });

  it("shows an empty frame and nothing else before the shot has a take", () => {
    const p = project();
    const html = renderToStaticMarkup(<PlanShotRow story={story(p)} projectId={p.id} shot={shot("a")} number={1} canAsk onModelMissing={noop} onVariations={noop} />);
    expect(html).toContain('class="plan-shot__picture plan-shot__picture--empty" aria-hidden="true"');
    expect(html).not.toContain("Open shot 1 large");
    expect(html).not.toContain("plan-shot__takes");
    expect(html).not.toContain("data-variations-of");
  });

  it("offers Variations for every shot once a shot has a take, off with the reason while the lead holds the project", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => undefined)));
    const fresh = project({ shots: [shot("a"), shot("b")] });
    expect(renderToStaticMarkup(<PlanTab story={story(fresh)} project={fresh} imageGallery={[]} chat={{}} onTab={noop} />)).not.toContain("Variations for every shot");
    const made = project({ shots: [shot("a", { takes: [take("t1", null)], activeTake: "t1" }), shot("b")] });
    const html = renderToStaticMarkup(<PlanTab story={story(made)} project={made} imageGallery={[]} chat={{}} onTab={noop} />);
    expect(html).toMatch(/<button type="button" class="secondary-button">Variations for every shot…<\/button>/);
    // Every row has its picture column: the take in use for the first, an empty frame for the second.
    expect(html.match(/[" ]plan-shot__picture[ "]/g)).toHaveLength(2);
    expect(html).toContain("--plan-shot-ratio:16 / 9");
    const held = renderToStaticMarkup(
      <LeadHoldProvider value="The lead is working.">
        <PlanTab story={story(made)} project={made} imageGallery={[]} chat={{}} onTab={noop} />
      </LeadHoldProvider>,
    );
    expect(held).toMatch(/disabled="" title="The lead is working\.">Variations for every shot…/);
  });
});

describe("style and brand kit (S15)", () => {
  it("shows a style's colours with a way to take one out", () => {
    const reference = { id: "r1", name: "Look", description: "", images: [], palette: ["#0a3d1a", "#f0e6c8"] };
    const html = renderToStaticMarkup(
      <ReferenceCard projectId="0123456789abcdef" reference={reference} usedBy={0} disabled={false} onEdit={noop} onRemove={noop}
        onRemovePicture={noop} onOpenPicker={noop} onFiles={noop} palette={reference.palette} onRemoveColour={noop}
        descriptionPlaceholder="The look in words: mood, materials, light" />,
    );
    expect(html).toContain("Remove colour #0a3d1a");
    expect(html).toContain("The look in words");
    expect(html).not.toContain("Not used by a shot yet");
  });

  it("renders the brand kit with the style use, logo, caption look and preview", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => undefined)));
    const p = project({
      references: { characters: [], places: [], styles: [{ id: "r1", name: "Look", description: "", images: [], palette: ["#0a3d1a"] }] },
      brand: { logo: null, logoCorner: "bottom-right", captions: { font: "Avenir", colour: "#0a3d1a", position: "top" }, styleUse: "words" },
    });
    const html = renderToStaticMarkup(<BrandKitPanel story={story(p)} project={p} imageGallery={[]} />);
    expect(html).toContain("How shots use the style");
    expect(html).toMatch(/checked=""[^>]*value="words"|value="words"[^>]*checked=""/);
    expect(html).toContain("Add logo");
    expect(html).toContain('<option value="Avenir" selected="">Avenir</option>');
    expect(html).toMatch(/aria-pressed="true"[^>]*>Top</);
    expect(html).toContain("brand-kit__frame-caption--top");
    expect(html).toContain("Fresh leaves, poured slowly.");
    expect(html).toContain("Add a style picture to see the caption on it.");
  });
});
