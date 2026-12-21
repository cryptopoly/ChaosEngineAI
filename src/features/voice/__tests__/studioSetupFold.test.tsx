import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import type { VoiceModelRow, VoiceRuntime } from "../../../types";
import { VoiceProvider } from "../VoiceContext";
import { StudioSetup } from "../VoiceStudioTab";
import type { VoiceCatalog } from "../speak/useVoiceCatalog";

function runtime(over: Partial<VoiceRuntime> = {}): VoiceRuntime {
  return {
    platform: "Windows",
    lane: "portable",
    installed: true,
    sttAvailable: true,
    ttsAvailable: true,
    ttsModelInstalled: true,
    vadAvailable: true,
    speakersAvailable: true,
    updateAvailable: false,
    sttBackend: null,
    ttsBackend: null,
    cuda: false,
    nvidiaGpu: true,
    // The GPU speech part is missing, so a task reads Missing.
    extras: [
      { id: "kokoro", label: "Kokoro", installed: true },
      { id: "speech-gpu", label: "Speech GPU", installed: false },
    ],
    workerPid: null,
    parts: [],
    install: { phase: "idle", phaseLabel: "", phaseIndex: 0, phaseTotal: 5, percent: 0, message: "", error: null, log: [], running: false, extras: [] },
    sttModels: [],
    ttsVoices: [],
    settings: { sttModel: "", language: "", ttsVoice: "af_heart", speed: 1, autoSend: false, autoRead: false, vadSilenceMs: 700, bargeIn: true, idleUnloadMinutes: 10 },
    ...over,
  } as VoiceRuntime;
}

const custom: VoiceModelRow = {
  key: "qwen3-tts-custom-1.7b-cuda", name: "Qwen3-TTS 1.7B CustomVoice", summary: "", repo: "Qwen/x", sizeGb: 4.52,
  languages: "10 languages", default: false, kind: "custom", lanes: ["cuda"],
  capabilities: { speak: true, style: true, clone: false, design: false }, supported: false, installed: false,
  download: { state: "idle", error: null },
};

const catalog = {
  voices: [], models: [custom], modelsAvailable: true, cloneAllowed: true, loaded: true, error: null,
  refresh: async () => {}, download: async () => {},
} as VoiceCatalog;

function render(rt: VoiceRuntime, cat: VoiceCatalog = catalog) {
  return renderToStaticMarkup(
    <VoiceProvider value={{ runtime: rt, platform: "Windows", refresh: () => {}, saveSettings: async () => {}, openVoiceModels: () => {} }}>
      <StudioSetup runtime={rt} catalog={cat} onOpenChat={() => {}} onOpenClone={() => {}} />
    </VoiceProvider>,
  );
}

describe("Voice setup on the Studio", () => {
  it("folds to one line once installed, even with a part missing, so Generate stays in view", () => {
    const html = render(runtime());
    expect(html).toMatch(/^<div class="span-2 voice-setup-panel voice-setup-panel--line"><div class="disclosure-group"><details class="disclosure"/);
    expect(html).toContain("Voice setup: some tasks still need a download. Open to install them");
    expect(html).not.toContain("voice-setup-chip");
  });

  it("folds to one chip when everything this computer can do is ready; the chip's title keeps the sentence", () => {
    const rt = runtime({ nvidiaGpu: false, extras: [{ id: "kokoro", label: "Kokoro", installed: true }] } as Partial<VoiceRuntime>);
    const html = render(rt, { ...catalog, models: [] });
    expect(html).toMatch(/^<details class="[^"]*voice-setup-panel--ready/);
    expect(html).toMatch(/<summary class="voice-setup-chip" title="Voice setup: everything this computer can do is ready">/);
    expect(html).toContain("Voice setup ready");
  });

  it("stays open after a failed install so Repair is in view", () => {
    const rt = runtime({
      extras: [{ id: "kokoro", label: "Kokoro", installed: true }],
      install: { phase: "error", phaseLabel: "", phaseIndex: 0, phaseTotal: 5, percent: 0, message: "", error: "pip failed", log: [], running: false, extras: [] },
    } as Partial<VoiceRuntime>);
    const html = render(rt);
    expect(html).not.toMatch(/^<details/);
    expect(html).toContain(">Repair Voice setup<");
  });
});
