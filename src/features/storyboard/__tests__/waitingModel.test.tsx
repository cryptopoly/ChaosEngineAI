/**
 * M1: a film whose model is on the disk but whose engine is not says so on every screen, in the words of the one engine
 * check, and never that no model is installed. Rendered with the real English texts.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { StoryboardEstimate } from "../../../api/storyboard";
import type { LeadReady } from "../../../api/storyboardLead";
import { MFLUX_MISSING, SDCPP_INSTALLABLE, SDCPP_MISSING, SDCPP_STATUS } from "../../../components/models/__tests__/fixtures";
import { adviceOptionLabel } from "../../../components/studio/adviceText";
import { engineMissingText } from "../../../components/studio/engineText";
import { liveText } from "../../../components/models/__tests__/liveText";
import { installSdcpp } from "../../../hooks/useSdcppInstall";
import type { StoryboardProject, WaitingModel } from "../../../types";
import { failureSentence } from "../failureText";
import { TimeLine } from "../flow/style/FlowParts";
import { RestDialog } from "../flow/rest/RestDialog";
import { TimeTable } from "../flow/overview/TimeTable";
import { timeRows } from "../flow/overview/overviewLogic";
import { WaitingModelNote } from "../WaitingModelHelp";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const engine = vi.hoisted(() => ({ start: vi.fn() }));
vi.mock("../../../api/sdcpp", () => ({ startSdcppInstall: engine.start, getSdcppStatus: engine.start }));

const t = (_key: string, options: Record<string, unknown> = {}) =>
  String(options.defaultValue).replace(/\{(\w+)\}/g, (_m, name: string) => String(options[name]));

const klein: WaitingModel = { id: "org/klein-mflux", name: "Klein", engineMissing: MFLUX_MISSING };
const ltx: WaitingModel = { id: "org/ltx-gguf", name: "LTX-2.5", engineMissing: SDCPP_MISSING };
const KLEIN_WAITS = "Klein: This model runs on the mflux engine, which is not installed yet.";
const LTX_WAITS = `LTX-2.5: ${engineMissingText(SDCPP_MISSING)}`;
const NONE_INSTALLED = /(No|no) (picture|clip|picture or clip|image) model is installed/;

const ready = {
  resolutions: {}, roomGb: 24, lookModels: [], canStart: false,
  lines: [
    { id: "pictures", level: "stop", code: "engine-missing", model: "Klein", modelId: klein.id, waiting: klein },
    { id: "clips", level: "stop", code: "engine-missing", model: "LTX-2.5", modelId: ltx.id, waiting: ltx },
  ],
} as unknown as LeadReady;

const estimate = (over: Partial<StoryboardEstimate>) =>
  ({ what: "both", stills: 2, clips: 2, seconds: null, missing: ["No image model can run yet."], waiting: { image: klein, video: ltx }, ...over }) as StoryboardEstimate;

describe("a film's model that waits for its engine", () => {
  it("Do the rest gives the reason and the way that helps: the engine's Studio, or another model", () => {
    const film = { id: "p1", revision: 1, defaults: {}, shots: [], references: { characters: [], places: [], styles: [] } } as unknown as StoryboardProject;
    const html = renderToStaticMarkup(
      <RestDialog project={film} ready={ready} chat={{ loadedChatModel: "Qwen", chatModels: [{ key: "q", label: "Qwen" }] }} hours={2}
        rest={{ current: "pictures", steps: [{ id: "pictures", state: "todo" }, { id: "clips", state: "todo" }] }}
        stepNames={{ style: "Style", cast: "Cast", shots: "Shots", pictures: "Pictures", clips: "Clips", timeline: "Timeline" }}
        onOpenAppTab={vi.fn()} onStart={vi.fn()} onCancel={vi.fn()} />,
    );
    expect(html).toContain(KLEIN_WAITS);
    expect(html).toContain(">Open Image Studio<");
    expect(html).toContain(LTX_WAITS);
    expect(html).toContain(">Get a clip model<"); // its engine cannot be installed here
    expect(html).not.toContain("Get a picture model");
    expect(html).not.toMatch(NONE_INSTALLED);
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Start<\/button>/);
  });

  it("Do the rest has the Install button itself for stable-diffusion.cpp, once though pictures and clips wait for it", async () => {
    const film = { id: "p1", revision: 1, defaults: {}, shots: [], references: { characters: [], places: [], styles: [] } } as unknown as StoryboardProject;
    engine.start.mockResolvedValue(SDCPP_STATUS);
    await installSdcpp(); // the button shows once the app knows the download's size
    const gguf = (name: string): WaitingModel => ({ id: name, name, engineMissing: SDCPP_INSTALLABLE });
    const show = (pictures: WaitingModel | null, clips: WaitingModel | null) => renderToStaticMarkup(
      <RestDialog project={film} chat={{ loadedChatModel: "Qwen", chatModels: [{ key: "q", label: "Qwen" }] }} hours={2}
        ready={{ ...ready, lines: [{ ...ready.lines[0], waiting: pictures ?? undefined }, { ...ready.lines[1], waiting: clips ?? undefined }] }}
        rest={{ current: "pictures", steps: [{ id: "pictures", state: "todo" }, { id: "clips", state: "todo" }] }}
        stepNames={{ style: "Style", cast: "Cast", shots: "Shots", pictures: "Pictures", clips: "Clips", timeline: "Timeline" }}
        onOpenAppTab={vi.fn()} onStart={vi.fn()} onCancel={vi.fn()} />,
    );
    for (const [pictures, clips] of [[gguf("Klein"), gguf("LTX-2.5")], [gguf("Klein"), null], [null, gguf("LTX-2.5")]]) {
      const html = show(pictures, clips);
      expect(html.match(/>Install \(48\.8 MB\)</g)).toHaveLength(1);
      expect(html).toContain(pictures && clips
        ? "Klein and LTX-2.5 run on the stable-diffusion.cpp engine, which is not installed yet."
        : `${(pictures ?? clips)!.name}: This model runs on the stable-diffusion.cpp engine, which is not installed yet.`);
      expect(html.match(/not installed yet/g)).toHaveLength(1);
      expect(html).not.toMatch(/Open (Image|Video) Studio|Get a/);
      expect(html).not.toMatch(NONE_INSTALLED);
    }

    // No build for the computer: the reason once, and the way to another model of each kind.
    const none = (name: string): WaitingModel => ({ id: name, name, engineMissing: SDCPP_MISSING });
    const noBuild = show(none("Klein"), none("LTX-2.5"));
    expect(noBuild).toContain("Klein and LTX-2.5 run on stable-diffusion.cpp, which the app cannot install on this computer.");
    expect(noBuild.match(/needs macOS 26/g)).toHaveLength(1);
    expect(noBuild).toContain(">Get a picture model<");
    expect(noBuild).toContain(">Get a clip model<");

    // The problems are said at once; the progress of the install is not said again with every figure.
    vi.useFakeTimers();
    try {
      const running = (bytesDone: number) => ({ ...SDCPP_STATUS, job: { ...SDCPP_STATUS.job, phase: "downloading", running: true, bytesDone, bytesTotal: 4e6 } });
      const said: string[][] = [];
      for (const bytesDone of [1e6, 2e6]) {
        engine.start.mockResolvedValue(running(bytesDone));
        await installSdcpp();
        const html = show(gguf("Klein"), gguf("LTX-2.5"));
        expect(html).toContain(`Downloading: ${bytesDone / 1e6} MB of 4 MB`);
        said.push(liveText(html));
      }
      expect(said[1]).toEqual(said[0]);
      expect(said[0].join(" ")).toContain("Klein and LTX-2.5 run on");
      expect(said[0]).toContain("Installing stable-diffusion.cpp.");
      expect(said[0].join(" ")).not.toMatch(/Downloading|Cancel/);
    } finally {
      engine.start.mockResolvedValue(SDCPP_STATUS);
      await installSdcpp(); // ends the asking
      vi.useRealTimers();
    }
  });

  it("Overview's times say it instead of a model to install", () => {
    const table = (pictures: StoryboardEstimate) => renderToStaticMarkup(
      <TimeTable draftSize={null} fullSize={{ width: 1280, height: 720 }} musicModel="none"
        rows={timeRows({ shots: 2, seconds: 10, musicSeconds: 10, music: "none", pictures, draftClips: estimate({}), fullClips: estimate({}) })} />,
    );
    const nothingKnown = table(estimate({}));
    expect(nothingKnown).toContain(KLEIN_WAITS);
    expect(nothingKnown.split(LTX_WAITS)).toHaveLength(2); // once, though two lines wait for it
    const picturesKnown = table(estimate({ stillSeconds: 40 }));
    expect(picturesKnown).toMatch(/data-row="draftClips">((?!<\/tr>).)*stable-diffusion.cpp engine not installed/);
    for (const html of [nothingKnown, picturesKnown]) expect(html).not.toMatch(/no model installed|model is installed/);
  });

  it("Overview says nothing about picture and clip models before it knows, whatever the music", () => {
    const html = renderToStaticMarkup(
      <TimeTable draftSize={null} fullSize={{ width: 1280, height: 720 }} musicModel={null}
        rows={timeRows({ shots: 2, seconds: 10, musicSeconds: 10, music: "no-model", pictures: null, draftClips: null, fullClips: null })} />,
    );
    expect(html).toContain("Not known yet. The times show here once the models are timed or estimated.");
    expect(html).not.toMatch(NONE_INSTALLED);
  });

  it("Style and Cast say it where the time would be", () => {
    const html = renderToStaticMarkup(<TimeLine estimate={null} count={4} missing={["Klein is downloaded."]} waiting={klein} />);
    expect(html).toContain(KLEIN_WAITS);
    expect(html).not.toContain("Klein is downloaded.");
  });

  it("a failed shot names the engine", () => {
    expect(failureSentence(t, { code: "engine-missing", kind: "clip", engine: "LTX-2.3 MLX" })).toBe("This model runs on the LTX-2.3 MLX engine, which is not installed yet.");
    expect(failureSentence(t, { code: "engine-missing", kind: "clip" })).toBe("The engine this shot's model runs on is not installed.");
  });

  it("the pickers mark it, recommended or not, and Overview says it under the picker with the way to its engine", () => {
    const row = { id: ltx.id, availableLocally: true, engineMissing: SDCPP_MISSING };
    const recommended = { ...row, advice: [{ job: "clip-from-picture", pick: "best", id: ltx.id } as never] };
    expect(adviceOptionLabel(t, "LTX-2.5", row, ["clip-from-picture"])).toBe("LTX-2.5 · Needs stable-diffusion.cpp");
    expect(adviceOptionLabel(t, "LTX-2.5", recommended, ["clip-from-picture"])).toBe("LTX-2.5 (recommended) · Needs stable-diffusion.cpp");
    // Not on the disk: its download brings the engine.
    expect(adviceOptionLabel(t, "LTX-2.5", { ...recommended, availableLocally: false }, ["clip-from-picture"])).toBe("LTX-2.5 (recommended)");
    const note = renderToStaticMarkup(<WaitingModelNote ready={ready} line="pictures" onOpenAppTab={vi.fn()} />);
    expect(note).toContain(KLEIN_WAITS);
    expect(note).toContain(">Open Image Studio<");
    expect(renderToStaticMarkup(<WaitingModelNote ready={null} line="pictures" />)).toBe("");
  });
});
