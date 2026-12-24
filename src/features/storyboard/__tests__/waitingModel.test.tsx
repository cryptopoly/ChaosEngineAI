/**
 * M1: a film whose model is on the disk but whose engine is not says so on every screen, in the words of the one engine
 * check, and never that no model is installed. Rendered with the real English texts.
 */
import type { ReactNode } from "react";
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
import { ModelsCard } from "../flow/overview/ModelsCard";
import { TimeTable } from "../flow/overview/TimeTable";
import { timeRows } from "../flow/overview/overviewLogic";
import { missingLines, modelsMissingReason } from "../storyboardLogic";
import { OpenFilmSettings, refusalText, StepModelNote, WaitingModelNote, waitingText } from "../WaitingModelHelp";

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

  it("Pictures and Clips say it once on their card, in the app's language, with the button that helps", () => {
    const priced = estimate({ missing: ["The project's image model, Klein, cannot run yet. It needs the mflux engine."], waiting: { image: klein } });
    const reason = modelsMissingReason(priced);
    expect(reason).toBe(KLEIN_WAITS); // also the tooltip of every button that is off, on every screen
    const html = renderToStaticMarkup(<StepModelNote estimate={priced} kind="image" reason={reason} onOpenAppTab={vi.fn()} />);
    expect(html.split(KLEIN_WAITS)).toHaveLength(2);
    expect(html).toContain(">Open Image Studio<");
    expect(html).not.toContain("cannot run yet");
    expect(refusalText("The project's image model, Klein, cannot run yet.", ready)).toBe(KLEIN_WAITS);
    expect(refusalText("The disk is full.", ready)).toBe("The disk is full.");
    // No model on the disk at all is said in the app's language too, each kind for itself.
    const none = estimate({ missing: ["No image model is installed.", "No video model is installed."], noModel: ["image", "video"], waiting: {} });
    expect(missingLines(none)).toEqual(["No picture model is installed. Get one under Images > Models.", "No clip model is installed. Get one under Video > Models."]);
    expect(missingLines({ ...none, missing: ["No image model is installed.", "LTX-2.5 cannot run yet."], noModel: ["image", null], waiting: { video: { ...klein, name: "LTX-2.5" } } }))
      .toEqual(["No picture model is installed. Get one under Images > Models.", KLEIN_WAITS.replace("Klein", "LTX-2.5")]);
    expect(missingLines({ missing: ["Klein cannot run yet."], noModel: ["image"], waiting: { image: klein } })).toEqual([KLEIN_WAITS]);
    expect(renderToStaticMarkup(<StepModelNote estimate={estimate({ missing: [], waiting: {} })} kind="image" reason={null} />)).toBe("");
  });

  it("each step offers the Install button for stable-diffusion.cpp, and after it says that the engine is checked", async () => {
    const gguf: WaitingModel = { id: "org/klein-gguf", name: "Klein", engineMissing: SDCPP_INSTALLABLE };
    const priced = estimate({ missing: ["The project's image model, Klein, cannot run yet."], waiting: { image: gguf } });
    const steps = () => [
      <StepModelNote estimate={priced} kind="image" reason={modelsMissingReason(priced)} onOpenAppTab={vi.fn()} />,
      <TimeLine estimate={null} count={4} waiting={gguf} onOpenAppTab={vi.fn()} />,
    ].map((step) => renderToStaticMarkup(step));
    // Two characters on Cast wait for one program: the second card says it in a few words.
    const second = () => renderToStaticMarkup(<TimeLine brief estimate={null} count={4} waiting={gguf} onOpenAppTab={vi.fn()} />);
    const overview = () => renderToStaticMarkup(
      <TimeTable draftSize={null} fullSize={{ width: 1280, height: 720 }} musicModel="none"
        rows={timeRows({ shots: 2, seconds: 10, musicSeconds: 10, music: "none", pictures: priced, draftClips: estimate({ waiting: { video: { ...gguf, id: "org/ltx-gguf", name: "LTX-2.5" } } }), fullClips: null })} />,
    );
    engine.start.mockResolvedValue(SDCPP_STATUS);
    await installSdcpp();
    for (const html of steps()) {
      expect(html).toContain("Klein: This model runs on the stable-diffusion.cpp engine, which is not installed yet.");
      expect(html.match(/>Install \(48\.8 MB\)</g)).toHaveLength(1);
      expect(html).not.toContain("Open Image Studio");
    }
    expect(second()).toContain("stable-diffusion.cpp engine not installed");
    expect(second()).not.toContain("<button");
    expect(overview()).toContain("Klein and LTX-2.5 run on the stable-diffusion.cpp engine, which is not installed yet.");
    engine.start.mockResolvedValue({ ...SDCPP_STATUS, source: "installed", installed: true, path: "/sd", updateAvailable: false });
    await installSdcpp();
    for (const html of steps()) {
      expect(html).toContain("The stable-diffusion.cpp engine is installed. The app is checking it now…");
      expect(html).not.toMatch(/not installed|<button/);
    }
    expect(second()).toContain("stable-diffusion.cpp engine not ready yet");
    expect(overview()).toContain("Not known yet. The times show here");
    expect(overview()).not.toContain("not installed");
    engine.start.mockResolvedValue(SDCPP_STATUS);
    await installSdcpp();
  });

  it("the Board says it once for pictures and clips that wait for the same program", () => {
    const waiting = { image: { ...klein, engineMissing: SDCPP_INSTALLABLE }, video: { ...ltx, engineMissing: SDCPP_INSTALLABLE } };
    const missing = ["The project's image model, Klein, cannot run yet.", "The project's video model, LTX-2.5, cannot run yet.", "No music model is installed."];
    expect(missingLines({ missing, waiting })).toEqual(["Klein and LTX-2.5 run on the stable-diffusion.cpp engine, which is not installed yet.", "No music model is installed."]);
    expect(missingLines({ missing: missing.slice(1), waiting })).toEqual(["LTX-2.5: This model runs on the stable-diffusion.cpp engine, which is not installed yet.", "No music model is installed."]);
    expect(missingLines(estimate({ missing }))).toEqual([KLEIN_WAITS, LTX_WAITS, "No music model is installed."]);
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

describe("a film's model that is probably too large for this computer", () => {
  const figures = { needGb: 60.2, usableGb: 48 };
  const flux: WaitingModel = { id: "org/flux", name: "FLUX.1 Dev", tooLarge: figures };
  const LEFT_OUT = /FLUX\.1 Dev is downloaded, but it is probably too large for this computer: it takes about 60\.2 GB, and a model can use about 48 GB here\..*You can still choose it for the film/;
  const WARNED = "This model needs about 60.2 GB at its recommended size, and a model can use about 48 GB here.";
  const line = (over: object) => ({ ...ready, lines: [{ id: "pictures", level: "stop", code: "too-large", model: "FLUX.1 Dev", ...over }] }) as unknown as LeadReady;

  it("left on Automatic: every screen says that it is downloaded and can be chosen, never that none is installed", () => {
    const priced = estimate({ missing: ["No image model here fits this computer well. FLUX.1 Dev is downloaded."], waiting: { image: flux } });
    const note = renderToStaticMarkup(<StepModelNote estimate={priced} kind="image" reason={modelsMissingReason(priced)} onOpenAppTab={vi.fn()} />);
    const picker = renderToStaticMarkup(<WaitingModelNote ready={line({ waiting: flux })} line="pictures" onOpenAppTab={vi.fn()} />);
    const style = renderToStaticMarkup(<TimeLine estimate={null} count={4} waiting={flux} onOpenAppTab={vi.fn()} />);
    for (const html of [note, picker, style]) {
      expect(html).toMatch(LEFT_OUT);
      expect(html).toContain(">Get a picture model<");
      expect(html).not.toContain("installed");
    }
    const times = renderToStaticMarkup(
      <TimeTable draftSize={null} fullSize={{ width: 1280, height: 720 }} musicModel="none"
        rows={timeRows({ shots: 2, seconds: 10, musicSeconds: 10, music: "none", pictures: priced, draftClips: estimate({ clipSeconds: 40, waiting: {} }), fullClips: estimate({ clipSeconds: 90, waiting: {} }) })} />,
    );
    expect(times).toMatch(/data-row="pictures">((?!<\/tr>).)*Probably too large here/);
    expect(failureSentence(t, { code: "model-too-large", kind: "still" })).toContain("Automatic leaves it out");
  });

  it("chosen for the film: it is used, with the Studios' warning", () => {
    const priced = estimate({ missing: [], waiting: {}, tooLarge: { image: figures }, imageModel: "FLUX.1 Dev" });
    expect(modelsMissingReason(priced)).toBeNull();
    expect(renderToStaticMarkup(<StepModelNote estimate={priced} kind="image" reason={null} />)).toContain(`FLUX.1 Dev: ${WARNED}`);
    expect(renderToStaticMarkup(<StepModelNote estimate={priced} kind="video" reason={null} />)).toBe("");
    const yes = { accepted: () => true, accept: vi.fn() };
    const box = renderToStaticMarkup(<StepModelNote estimate={priced} kind="image" reason={null} runAnyway={yes} />);
    expect(box).toContain('type="checkbox" checked=""');
    expect(box).toContain("Run anyway. I accept that the backend may crash.");
    // Nothing to say yes to while Make is off.
    expect(renderToStaticMarkup(<StepModelNote estimate={priced} kind="image" reason="Not now" runAnyway={yes} />)).not.toContain("checkbox");
    const chosen = line({ level: "warn", code: "keeps-look", tooLarge: figures });
    expect(renderToStaticMarkup(<WaitingModelNote ready={chosen} line="pictures" />)).toContain(WARNED);
    const film = { id: "p1", revision: 1, defaults: {}, shots: [], references: { characters: [], places: [], styles: [] } } as unknown as StoryboardProject;
    const rest = renderToStaticMarkup(
      <RestDialog project={film} ready={chosen} chat={{ loadedChatModel: "Qwen", chatModels: [{ key: "q", label: "Qwen" }] }} hours={2}
        rest={{ current: "pictures", steps: [{ id: "pictures", state: "todo" }] }}
        stepNames={{ style: "Style", cast: "Cast", shots: "Shots", pictures: "Pictures", clips: "Clips", timeline: "Timeline" }}
        onOpenAppTab={vi.fn()} onStart={vi.fn()} onCancel={vi.fn()} />,
    );
    expect(rest).toContain(`FLUX.1 Dev: ${WARNED}`);
    expect(rest).not.toMatch(/<button[^>]*disabled=""[^>]*>Start<\/button>/);
  });

  it("larger than all the memory: it cannot run, and no screen says that it can be chosen anyway", () => {
    const over: WaitingModel = { ...flux, tooLarge: { needGb: 90.2, usableGb: 48, overTotal: true } };
    const said = "FLUX.1 Dev is downloaded, but it cannot run on this computer: it takes about 90.2 GB, more than all of its memory. Choose a smaller model.";
    const priced = estimate({ missing: ["The project's image model, FLUX.1 Dev, cannot run yet."], waiting: { image: over } });
    expect(modelsMissingReason(priced)).toBe(said);
    const html = renderToStaticMarkup(<WaitingModelNote ready={line({ waiting: over })} line="pictures" onOpenAppTab={vi.fn()} />);
    expect(html).toContain(said);
    expect(html).toContain(">Get a picture model<");
  });

  it("one that only just fits: how little it leaves, not two figures that say it fits (SF-14)", () => {
    const tight: WaitingModel = { ...flux, tooLarge: { needGb: 20.8, usableGb: 21.4 } };
    expect(waitingText(tight)).toContain("only just fits: it takes about 20.8 GB of the 21.4 GB a model can use on this computer, which leaves too little for the rest of the work.");
    expect(waitingText({ ...tight, engineMissing: MFLUX_MISSING })).toMatch(/not installed.* It would also only just fit: it takes about 20\.8 GB of the 21\.4 GB/);
    expect(waitingText({ ...tight, tooLarge: { needGb: null, usableGb: 21.4 } })).toContain("probably too large");
  });

  it("without its engine too: both reasons, the engine first, with the way to install it", () => {
    for (const [engine, button] of [[MFLUX_MISSING, "Open Image Studio"], [SDCPP_MISSING, "Get a picture model"]] as const) {
      const both: WaitingModel = { ...flux, engineMissing: engine };
      const said = `FLUX.1 Dev: ${engineMissingText(engine)} It is also probably too large for this computer: it takes about 60.2 GB, and a model can use about 48 GB here, so Automatic would not take it.`;
      const priced = estimate({ missing: ["No image model can run yet. FLUX.1 Dev is downloaded."], waiting: { image: both } });
      expect(modelsMissingReason(priced)).toBe(said);
      for (const html of [
        renderToStaticMarkup(<StepModelNote estimate={priced} kind="image" reason={modelsMissingReason(priced)} onOpenAppTab={vi.fn()} />),
        renderToStaticMarkup(<WaitingModelNote ready={line({ code: "engine-missing", waiting: both })} line="pictures" onOpenAppTab={vi.fn()} />),
        renderToStaticMarkup(<TimeLine estimate={null} count={4} waiting={both} onOpenAppTab={vi.fn()} />),
      ]) {
        expect(html).toContain(said);
        expect(html).toContain(`>${button}<`);
      }
      // Chosen for the film: the picker's own notice says both for an engine without a banner of its own (FilmModelAdvice).
      const chosen = renderToStaticMarkup(<WaitingModelNote ready={line({ code: "engine-missing", waiting: both })} line="pictures" chosen onOpenAppTab={vi.fn()} />);
      expect(chosen.includes(said)).toBe(engine === MFLUX_MISSING);
    }
  });

  it("the pickers mark it", () => {
    const row = { id: flux.id, availableLocally: true, fit: { status: "wont-fit" } };
    expect(adviceOptionLabel(t, "FLUX.1 Dev", row, ["pictures-look"])).toBe("FLUX.1 Dev · Probably too large here");
    expect(adviceOptionLabel(t, "FLUX.1 Dev", { ...row, availableLocally: false }, ["pictures-look"])).toBe("FLUX.1 Dev");
  });
});

describe("a film whose model is not on this computer", () => {
  const lost: WaitingModel = { id: "org/Old-Picture-1", name: "Old-Picture-1", absent: "not-offered" };
  const removed: WaitingModel = { id: "org/ltx-gguf", name: "LTX-2.5", absent: "not-installed" };
  const LOST = "This film uses Old-Picture-1, which is no longer offered on this computer. Choose another model for the film, under Models on Overview.";
  const REMOVED = "This film uses LTX-2.5, which is not installed. Install it, or choose another model for the film, under Models on Overview.";
  const lines = {
    ...ready,
    lines: [
      { id: "pictures", level: "stop", code: "not-offered", model: lost.name, modelId: lost.id, waiting: lost },
      { id: "clips", level: "stop", code: "not-installed", model: removed.name, modelId: removed.id, waiting: removed },
    ],
  } as unknown as LeadReady;
  const film = {
    id: "p1", revision: 1, defaults: { imageModel: lost.id, videoModel: removed.id, width: 1280, height: 720 }, shots: [],
    references: { characters: [], places: [], styles: [] },
  } as unknown as StoryboardProject;

  it("Overview names it, never by its raw id, and does not say that none is installed", () => {
    const priced = estimate({ missing: ["The film's image model, Old-Picture-1, is no longer offered."], waiting: { image: lost, video: removed } });
    const table = renderToStaticMarkup(
      <TimeTable draftSize={null} fullSize={{ width: 1280, height: 720 }} musicModel="none"
        rows={timeRows({ shots: 2, seconds: 10, musicSeconds: 10, music: "none", pictures: priced, draftClips: priced, fullClips: priced })} />,
    );
    const card = renderToStaticMarkup(
      <ModelsCard story={{ busy: false, op: vi.fn() } as never} project={film} ready={lines} chat={{ chatModels: [] } as never} onOpenAppTab={vi.fn()}
        imageModels={[{ id: "org/other", name: "Other" }]} videoModels={[{ id: "org/clip", name: "Clip" }]} />,
    );
    for (const html of [table, card]) {
      expect(html).toContain(LOST);
      expect(html).toContain(REMOVED);
      expect(html).not.toMatch(NONE_INSTALLED);
      expect(html.replace(/value="[^"]*"/g, "")).not.toContain(lost.id);
    }
    expect(card).toContain(">Old-Picture-1 (no longer offered)</option>");
    expect(card).toContain(">Other</option>"); // the picker to choose another with is right there
    // One way to get a model, under the one that can be downloaded.
    expect(card).not.toContain('data-testid="get-model-image-models"');
    expect(card).toContain('data-testid="get-model-video-models"');
    expect(card).not.toMatch(/Get a (picture|clip) model/);
  });

  it("a model that is gone is changed on Overview, one that was removed is got again", () => {
    const priced = estimate({ missing: ["gone"], waiting: { image: lost, video: removed } });
    const show = (note: ReactNode) => renderToStaticMarkup(<OpenFilmSettings.Provider value={vi.fn()}>{note}</OpenFilmSettings.Provider>);
    for (const html of [
      show(<StepModelNote estimate={priced} kind="image" reason={LOST} onOpenAppTab={vi.fn()} />),
      show(<TimeLine estimate={null} count={4} waiting={lost} onOpenAppTab={vi.fn()} />),
    ]) {
      expect(html).toContain(">Go to Overview<");
      expect(html).not.toContain("Get a picture model");
    }
    expect(show(<StepModelNote estimate={priced} kind="video" reason={REMOVED} onOpenAppTab={vi.fn()} />)).toContain(">Get a clip model<");
  });

  it("the times, the steps and Do the rest say it once, in the app's language", () => {
    const priced = estimate({ stillSeconds: null, missing: ["The film's image model, Old-Picture-1, is no longer offered."], waiting: { image: lost } });
    expect(modelsMissingReason(priced)).toBe(LOST);
    expect(refusalText("The film's image model, Old-Picture-1, is no longer offered.", lines)).toBe(LOST);
    const html = renderToStaticMarkup(
      <RestDialog project={film} ready={lines} chat={{ loadedChatModel: "Qwen", chatModels: [{ key: "q", label: "Qwen" }] }} hours={2}
        rest={{ current: "pictures", steps: [{ id: "pictures", state: "todo" }, { id: "clips", state: "todo" }] }}
        stepNames={{ style: "Style", cast: "Cast", shots: "Shots", pictures: "Pictures", clips: "Clips", timeline: "Timeline" }}
        onOpenAppTab={vi.fn()} onStart={vi.fn()} onCancel={vi.fn()} />,
    );
    expect(html.split(LOST)).toHaveLength(2);
    expect(html.split(REMOVED)).toHaveLength(2);
    expect(html).not.toMatch(NONE_INSTALLED);
  });
});
