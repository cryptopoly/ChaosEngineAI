import { afterEach, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import type { ModelAdvicePick, MusicInstallJob, MusicModelVariant, MusicRuntimeStatus, MusicSoundRuntime } from "../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import type { UseMusicState } from "../../../hooks/useMusicState";
import { MusicModelsPage } from "../MusicModelsPage";
import { MusicStudioTab } from "../MusicStudioTab";
import { PackInstallNotice } from "../PackInstallNotice";
import { INITIAL_GENERATION, classifyMusicError, defaultForm, generationReducer, pickDefaultVariant, songModelFor } from "../musicLogic";
import { rememberLicenceAccepted } from "../musicLicence";

const IDLE: MusicInstallJob = {
  phase: "idle", phaseLabel: "", phaseIndex: 0, phaseTotal: 0, percent: 0, message: "", error: null, log: [], startedAt: 0, finishedAt: 0, running: false,
};

type Status = "fits" | "tight" | "wont-fit";
const fit = (status: Status) => ({ status, needGb: 20, usableGb: 24, headroomPct: 10, reason: "", basis: "estimated" as const });
const best = (row: { id: string; name: string }, ...jobs: ModelAdvicePick["job"][]): ModelAdvicePick[] =>
  jobs.map((job) => ({ job, pick: "best", id: row.id, name: row.name, reason: "", thin: false, tight: false, installed: false, gated: false }) as unknown as ModelAdvicePick);

function row(over: Partial<MusicModelVariant>): MusicModelVariant {
  return {
    id: "turbo", familyId: "ace-step-1.5", name: "ACE-Step 1.5 turbo", provider: "p", repo: "r/turbo", link: "https://huggingface.co/r/turbo", engine: "acestep",
    engineModel: "acestep-v15-turbo", makes: ["songs", "instrumental"], platforms: ["apple-silicon"], sizeGb: 10.1, maxSeconds: 600, minSeconds: 10,
    licence: { id: "mit", name: "MIT", commercial: "yes", gated: false }, estimates: { basis: "measured", peakGb: 22.9 }, defaultSettings: { seconds: 60 },
    availableLocally: false, missingRequires: [], ...over,
  };
}
const TURBO = row({});
const FLASH = row({
  id: "flash", name: "ACE Music V1 Flash", repo: "r/flash", pack: "acemusic", familyId: "ace-music-v1", engineModel: "flash", sizeGb: 8.6,
  licence: { id: "ace", name: "ACE Music licence", commercial: "limited", gated: false, acceptInApp: true },
});
const SOUND = row({
  id: "small", kind: "sound", pack: "sound", name: "Stable Audio Open Small", repo: "r/small", familyId: "stable-audio-open", makes: ["sfx"], sizeGb: 2.6, maxSeconds: 11, minSeconds: 1,
  licence: { id: "stability", name: "Stability licence", commercial: "limited", gated: true },
});

const pack = (over: Partial<MusicSoundRuntime> = {}): MusicSoundRuntime =>
  ({ lane: "mlx", unavailableReason: null, installed: false, engine: "e", workerRunning: false, loadedModel: null, install: IDLE, ...over });

/** The state of a fresh home on a computer where these are the fits. */
function computer(songs: Status, over: Record<string, unknown> = {}, rows: Partial<{ turbo: MusicModelVariant; flash: MusicModelVariant; sound: MusicModelVariant }> = {}): UseMusicState {
  const turbo = rows.turbo ?? { ...TURBO, fit: fit(songs) };
  const flash = rows.flash ?? { ...FLASH, fit: fit(songs), ...(songs === "wont-fit" ? {} : { advice: best(FLASH, "song", "instrumental") }) };
  const sound = rows.sound ?? { ...SOUND, fit: fit("fits"), advice: best(SOUND, "sound") };
  const families = [
    { id: "ace-step-1.5", name: "ACE-Step 1.5", provider: "p", defaultVariantId: turbo.id, variants: [turbo] },
    { id: "ace-music-v1", name: "ACE Music", provider: "p", defaultVariantId: flash.id, variants: [flash] },
  ];
  const noop = () => undefined;
  const selected = pickDefaultVariant(families, "song");
  return {
    families: [...families, { id: "stable-audio-open", kind: "sound", name: "Stable Audio Open", provider: "p", defaultVariantId: sound.id, variants: [sound] }],
    variants: [turbo, flash], soundVariants: [sound], soundVariant: sound, installedSoundVariants: [], installedVariants: [], hasInstalledModel: false,
    runtime: {
      lane: "mlx", unavailableReason: null, installed: false, engine: "acestep", workerRunning: false, loadedModel: null, idleUnloadMinutes: 10, embedTag: true,
      libraryDir: "/lib", settings: { idleUnloadMinutes: 10 }, install: IDLE, sound: pack(), acemusic: pack(),
    } as MusicRuntimeStatus,
    downloads: {}, installJob: IDLE, soundInstallJob: IDLE, aceMusicInstallJob: IDLE, catalogLoaded: true, selectedModelId: null, selectedVariant: selected,
    studioMode: "music", setStudioMode: noop, openStudio: noop,
    studio: { form: defaultForm(selected), generation: INITIAL_GENERATION, running: false, progress: null, estimate: null, setForm: noop, replaceForm: noop, dismissError: noop },
    sounds: { running: false }, library: { items: [], unsaved: [], diskBytes: 0, loaded: true },
    ...over,
  } as unknown as UseMusicState;
}

const noop = () => undefined;
const models = (music: UseMusicState) =>
  renderToStaticMarkup(<MusicModelsPage music={music} backendOnline availability="all" onAvailabilityChange={noop} onOpenExternalUrl={noop} />);
const studio = (music: UseMusicState) => renderToStaticMarkup(<MusicStudioTab music={music} backendOnline onTabChange={noop} />);
/** The first card with its buttons. */
const card = (html: string) => /<div class="callout quiet music-models__first-run">.*?(?=<div class="media-model-table)/s.exec(html)?.[0] ?? "";
const buttons = (html: string) => [...html.matchAll(/<button[^>]*>([^<]*)<\/button>/g)].map((match) => match[1]);

function accept(...rows: MusicModelVariant[]) {
  const store = new Map<string, string>();
  vi.stubGlobal("window", { localStorage: { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v) } });
  for (const entry of rows) rememberLicenceAccepted(entry.id, entry.licence.id);
}
afterEach(() => vi.unstubAllGlobals());

describe("the first card of Music Models (SND-03, SND-12)", () => {
  it("names no song model where none fits, but the sound model that does", () => {
    const html = card(models(computer("wont-fit")));
    expect(html).toContain("No song model fits this computer. Stable Audio Open Small (2.6 GB, Stability licence) makes sound effects here.");
    expect(html).not.toContain("ACE-Step");
    expect(html).not.toContain("fits this machine");
    expect(buttons(html)).toEqual(["Accept licence"]);
  });

  it("says only that none fits where no sound model runs either, and offers nothing", () => {
    const html = card(models(computer("wont-fit", {}, { sound: { ...SOUND, fit: fit("wont-fit") } })));
    expect(html).toContain("No song model fits this computer.");
    expect(buttons(html)).toEqual([]);
  });

  it("does not say that a tight fit fits", () => {
    const html = card(models(computer("tight")));
    expect(html).toContain("ACE Music V1 Flash (8.6 GB, ACE Music licence) runs on this computer, with little memory to spare.");
    expect(html).not.toContain("fits this machine");
  });

  it("takes licence, pack and files in that order, and never the other model's pack", () => {
    const fresh = models(computer("fits"));
    expect(card(fresh)).toContain("ACE Music V1 Flash (8.6 GB, ACE Music licence) fits this machine.");
    expect(buttons(card(fresh))).toEqual(["Accept licence"]);
    expect(fresh).not.toContain("Install the music pack");
    accept(FLASH);
    const accepted = models(computer("fits"));
    expect(buttons(card(accepted))).toEqual(["Install the ACE Music pack"]);
    // Once on the page, not again under the row.
    expect(accepted.split("ACE Music runs in a pack of its own.")).toHaveLength(2);
    const running = { ...IDLE, running: true, percent: 40 };
    expect(buttons(card(models(computer("fits", { aceMusicInstallJob: running }))))).toEqual(["Cancel", "Download ACE Music V1 Flash"]);
    const runtime = { ...computer("fits").runtime, acemusic: pack({ installed: true }) };
    expect(buttons(card(models(computer("fits", { runtime }))))).toEqual(["Download ACE Music V1 Flash"]);
    expect(card(models(computer("fits", { runtime, downloads: { [FLASH.repo]: { repo: FLASH.repo, state: "downloading", progress: 0.1 } } })))).toBe("");
  });

  it("shows the music pack's banner, with the model's name, once a model that needs it is downloaded or chosen", () => {
    expect(models(computer("fits"))).not.toContain("needs the music pack");
    const turbo = { ...TURBO, fit: fit("fits"), availableLocally: true };
    const downloaded = models(computer("fits", {}, { turbo }));
    expect(downloaded).toContain("ACE-Step 1.5 turbo needs the music pack");
    expect(buttons(downloaded)).toContain("Install the music pack");
    expect(models(computer("fits", { selectedModelId: "turbo" }))).toContain("ACE-Step 1.5 turbo needs the music pack");
    expect(models(computer("fits", { installJob: { ...IDLE, error: "pip exited with 1" } }))).toContain("pip exited with 1");
  });

  it("leaves the pack under another model's row while the card still asks for its own licence", () => {
    const other = { ...SOUND, id: "other", name: "Stable Audio Open 1.0", repo: "r/other", fit: fit("fits") };
    const base = computer("wont-fit");
    const music = { ...base, soundVariants: [...base.soundVariants, other], families: base.families.map((family) => (family.kind === "sound" ? { ...family, variants: [...family.variants, other] } : family)) } as UseMusicState;
    accept(other);
    expect(buttons(card(models(music)))).toEqual(["Accept licence"]);
    expect(buttons(models(music))).toContain("Install the sounds pack");
    accept(other, SOUND);
    expect(buttons(card(models(music)))).toEqual(["Install the sounds pack"]);
    expect(models(music).split("Sound effects run in a small pack of their own.")).toHaveLength(2);
  });

  it("names the song model that runs here also in an Instrumental Studio, with little memory to spare", () => {
    // The catalogue's instrumental pick is a sound model on such a computer.
    const music = computer("tight", {}, { flash: { ...FLASH, fit: fit("tight"), advice: best(FLASH, "song") } });
    const instrumental = { ...music, studio: { ...music.studio, form: { ...music.studio.form, mode: "instrumental" } } } as UseMusicState;
    expect(card(models(instrumental))).toContain("ACE Music V1 Flash (8.6 GB, ACE Music licence) runs on this computer, with little memory to spare.");
    expect(songModelFor([{ ...TURBO, fit: fit("tight") }], "instrumental")?.id).toBe("turbo");
    expect(songModelFor([{ ...TURBO, fit: fit("wont-fit") }], "instrumental")).toBeNull();
  });

  it("offers no licence and no download on the row of a model for other computers", () => {
    const cuda = { ...SOUND, platforms: ["cuda"], fit: { ...fit("fits"), status: "unknown" as const, needGb: null, headroomPct: null } };
    const html = models(computer("fits", {}, { sound: { ...cuda, advice: undefined } }));
    const rowHtml = html.slice(html.indexOf('data-model-id="small"'));
    expect(rowHtml).toContain("Not for this machine");
    expect(buttons(rowHtml).filter((label) => /licence|download|install/i.test(label))).toEqual([]);
    expect(rowHtml).not.toContain("Needs licence");
  });

  it("offers no licence and no download where music cannot run at all (FS-19)", () => {
    const runtime = { ...computer("fits").runtime, unavailableReason: "Music needs a Mac.", acemusic: undefined, sound: undefined };
    const html = models(computer("fits", { runtime }));
    expect(html).toContain("Not available on this computer yet");
    expect(buttons(html).filter((label) => /licence|download|install/i.test(label))).toEqual([]);
    expect(html).not.toContain("Needs licence");
  });
});

describe("a failed pack install says why (SND-13)", () => {
  const failed = (log: string[]) =>
    renderToStaticMarkup(
      <PackInstallNotice pack={pack()} job={{ ...IDLE, error: "Only 0.2 GB free; the music pack needs about 4 GB.", log }} title="T" failedTitle="Failed" body="B" onInstall={noop} onCancel={noop} />,
    );

  it("with the job's sentence, and no word about details that are not there", () => {
    const html = failed([]);
    expect(html).toMatch(/role="alert">Only 0\.2 GB free; the music pack needs about 4 GB\.</);
    expect(html).not.toContain("The details are below");
    expect(html).not.toContain("Technical details");
  });

  it("and with the log when there is one", () => {
    const html = failed(["ERROR: no wheel"]);
    expect(html).toContain("Only 0.2 GB free");
    expect(html).toContain("The details are below");
    expect(html).toContain("ERROR: no wheel");
  });
});

describe("Music Studio before it can make a track", () => {
  it("asks for no pack where no song model fits, and leads to the sounds", () => {
    const html = studio(computer("wont-fit"));
    expect(html).toContain("No song model fits this computer. Stable Audio Open Small makes sound effects here.");
    expect(buttons(html)).toContain("Switch to Sounds");
    expect(html).not.toContain("pack is not installed yet");
  });

  it("asks for the pack of the model it recommends", () => {
    const html = studio(computer("fits"));
    expect(html).toContain("The ACE Music pack is not installed yet.");
    expect(html).not.toContain("The music pack is not installed yet.");
  });
});

describe("a track that needs more than this computer has (SND-17)", () => {
  const refused = (turbo: Partial<MusicModelVariant>, flash: Partial<MusicModelVariant>) => {
    const rows = { turbo: { ...TURBO, availableLocally: true, ...turbo }, flash: { ...FLASH, ...flash } };
    const form = { ...defaultForm(TURBO), caption: "piano", mode: "instrumental" as const, seconds: 120 };
    let generation = generationReducer(INITIAL_GENERATION, { type: "start", at: 1, form });
    generation = generationReducer(generation, { type: "failed", error: classifyMusicError("Not enough free memory: 23 GB needed.", 503) });
    const base = computer("fits", {}, rows);
    return studio({
      ...base, selectedVariant: rows.turbo, installedVariants: [rows.turbo], hasInstalledModel: true,
      runtime: { ...base.runtime, installed: true }, studio: { ...base.studio, form, generation },
    } as unknown as UseMusicState);
  };

  it("does not advise a shorter track, and says that no song model fits", () => {
    const html = refused({ fit: fit("wont-fit") }, { fit: fit("wont-fit") });
    expect(html).toContain("ACE-Step 1.5 turbo needs more memory than this computer has for it. No song model fits this computer.");
    expect(html).not.toContain("shorter length");
  });

  it("names the song model that fits", () => {
    const html = refused({ fit: fit("wont-fit") }, { fit: fit("fits") });
    expect(html).toContain("ACE Music V1 Flash fits this computer.");
    expect(html).not.toContain("shorter length");
  });

  it("does not say that a tight one fits", () => {
    const html = refused({ fit: fit("wont-fit") }, { fit: fit("tight") });
    expect(html).toContain("ACE Music V1 Flash runs on this computer, with little memory to spare.");
    expect(html).not.toContain("fits this computer");
  });

  it("still offers a shorter length where the memory is only taken now", () => {
    expect(refused({ fit: fit("fits") }, { fit: fit("fits") })).toContain("Use a shorter length");
  });
});
