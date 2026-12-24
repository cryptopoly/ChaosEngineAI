import { afterEach, describe, expect, it, vi } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { LicenceScreen } from "../../../components/LicenceScreen";
import type { ModelLicence } from "../../../components/LicenceChip";
import type { UseMusicState } from "../../../hooks/useMusicState";
import type { MusicInstallJob, MusicModelVariant, MusicRuntimeStatus, MusicSoundRuntime } from "../../../types";
import { MusicLibraryTab } from "../MusicLibraryTab";
import { MusicModelsPage } from "../MusicModelsPage";
import { MusicStudioHeader, musicReady } from "../MusicStudioHeader";
import { rememberLicenceAccepted } from "../musicLicence";

const IDLE: MusicInstallJob = {
  phase: "idle", phaseLabel: "idle", phaseIndex: 0, phaseTotal: 4, percent: 0, message: "", error: null, log: [], startedAt: 0, finishedAt: 0, running: false,
};

const ACE: MusicModelVariant = {
  id: "ACE-Music/ACE-Music-V1-Flash", pack: "acemusic", familyId: "ace-music-v1", name: "ACE Music V1 Flash", provider: "ACE Music",
  repo: "ACE-Music/ACE-Music-V1-Flash", link: "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash", engine: "acemusic",
  engineModel: "ace-music-v1-flash", makes: ["songs", "instrumental"], platforms: ["apple-silicon", "cuda"], sizeGb: 10.6,
  maxSeconds: 600, minSeconds: 10, estimates: { basis: "estimated" }, defaultSettings: { seconds: 120 }, availableLocally: true, missingRequires: [],
  licence: {
    id: "ace-music-v1-flash-community", name: "ACE Music v1 Flash Community License", commercial: "limited", gated: false, acceptInApp: true,
    attribution: "ACE Music", attributionUrl: "https://acemusic.ai", summaryLines: ["Free under US$500,000 a year."],
  },
};

function pack(over: Partial<MusicSoundRuntime> = {}): MusicSoundRuntime {
  return { lane: "cuda", unavailableReason: null, installed: true, engine: "acemusic", workerRunning: false, loadedModel: null, install: IDLE, ...over };
}

function state(ace: MusicSoundRuntime, over: Record<string, unknown> = {}): UseMusicState {
  const runtime = {
    lane: "cuda", unavailableReason: null, installed: false, engine: "acestep", workerRunning: false, loadedModel: null, idleUnloadMinutes: 10,
    embedTag: true, libraryDir: "/lib", settings: { idleUnloadMinutes: 10 }, install: IDLE, acemusic: ace,
  } as MusicRuntimeStatus;
  return {
    runtime, families: [{ id: "ace-music-v1", name: "ACE Music", provider: "ACE Music", defaultVariantId: ACE.id, variants: [ACE] }],
    variants: [ACE], downloads: {}, installJob: IDLE, aceMusicInstallJob: ace.install, catalogLoaded: true, selectedVariant: ACE,
    installedVariants: [ACE], hasInstalledModel: true, soundVariants: [], soundVariant: null, studioMode: "music",
    studio: { running: false, form: { mode: "song" } }, sounds: { running: false },
    library: { items: [], unsaved: [], diskBytes: 0, loaded: true },
    ...over,
  } as unknown as UseMusicState;
}

const noop = () => undefined;
const header = (music: UseMusicState) => renderToStaticMarkup(<MusicStudioHeader music={music} onOpenExternalUrl={noop} />);
const models = (music: UseMusicState) =>
  renderToStaticMarkup(
    <MusicModelsPage music={music} backendOnline availability="all" onAvailabilityChange={noop} onOpenExternalUrl={noop} />,
  );

function acceptLicence() {
  const store = new Map<string, string>();
  vi.stubGlobal("window", { localStorage: { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v) } });
  rememberLicenceAccepted(ACE.id, ACE.licence.id);
}

afterEach(() => vi.unstubAllGlobals());

describe("ACE Music in the Studio", () => {
  it("is ready on its own pack, whatever the music pack says", () => {
    expect(musicReady(state(pack()))).toBe(true);
    expect(musicReady(state(pack({ installed: false })))).toBe(false);
    expect(musicReady(state(pack({ unavailableReason: "No program for this computer." })))).toBe(false);
  });

  it("shows the linked name in view, ready or not", () => {
    for (const music of [state(pack()), state(pack({ installed: false }))]) {
      const html = header(music);
      expect(html).toContain("music-studio__attribution");
      expect(html).toMatch(/<button[^>]*title="https:\/\/acemusic\.ai"[^>]*>ACE Music<\/button>/);
    }
    expect(header(state(pack({ installed: false })))).toContain("ACE Music pack not installed");
  });

  it("shows the link in the library while it holds one of its tracks", () => {
    const item = { id: "t1", kind: "track", title: "A", caption: "b", lyrics: "", tags: [], createdAt: 1, updatedAt: 1, audio: "t1.flac", model: ACE.id };
    const render = (items: unknown[]) =>
      renderToStaticMarkup(
        <MusicLibraryTab music={state(pack(), { library: { items, unsaved: [], diskBytes: 1, loaded: true } })} backendOnline onTabChange={noop} onOpenExternalUrl={noop} />,
      );
    expect(render([item])).toContain("https://acemusic.ai");
    expect(render([{ ...item, model: "ACE-Step/Ace-Step1.5" }])).not.toContain("https://acemusic.ai");
  });
});

describe("ACE Music on the models page", () => {
  it("asks for the licence first, then offers its pack", () => {
    const before = models(state(pack({ installed: false })));
    expect(before).toContain("Accept licence");
    // It is the row's one labelled action, styled as every other row's.
    expect(before).toMatch(/class="primary-button model-row-action"[^>]*>Accept licence</);
    expect(before).not.toContain("Install the ACE Music pack");
    acceptLicence();
    const after = models(state(pack({ installed: false })));
    expect(after).not.toContain("Accept licence");
    expect(after).toContain("Install the ACE Music pack");
    expect(after).toContain("About 9.5 GB");
  });
});

describe("a licence accepted in the app", () => {
  it("never sends the reader to accept on Hugging Face", () => {
    const licence: ModelLicence = { ...ACE.licence, summary: "x" };
    const html = renderToStaticMarkup(
      <LicenceScreen entry={ACE} licence={licence} accepted={false} onAccept={noop} onDismiss={noop} onOpenHub={noop} onOpenFull={noop} />,
    );
    expect(html).toContain("Accept licence");
    expect(html).toContain("Read the full licence");
    expect(html).not.toContain("Open on Hugging Face");
    expect(html).not.toContain("gated");
  });
});
