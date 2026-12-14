/**
 * Voice Studio shows the catalogue's advice with the same line as the other studios: the recommended mark and its
 * reason under the cloning model, the Speak model line and the speech to text model. No fair comparison covers
 * these models, so every reason says the order is the app's own default.
 */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import type { ModelAdvicePick, SttModel, VoiceModelRow, VoiceRuntime } from "../../../types";
import type { CloneModel } from "../clone/cloneApi";
import { CloneModelPicker } from "../clone/CloneModelPicker";
import { SpeakModelLine } from "../speak/SpeakModelLine";
import { TranscribeSettings } from "../studio/TranscribeSettings";

function pick(over: Partial<ModelAdvicePick>): ModelAdvicePick {
  return {
    job: "speech", pick: "best", id: "m", name: "M", reason: "The app's default. No independent ranking covers these voices.",
    thin: true, tight: false, installed: true, sizeGb: 2, gated: false, seconds: null, licence: null, ...over,
  };
}

const MARK = '<span class="badge accent">Recommended</span>';

describe("the recommended mark in Voice Studio", () => {
  it("is under the cloning model that is the pick, with a reason that says the evidence is thin", () => {
    const base = { supported: true, installed: true, sizeGb: 2.5, download: { state: "idle" }, estimates: {} };
    const big = { ...base, key: "qwen3-tts-1.7b", name: "Qwen3-TTS 1.7B Base", default: true, advice: [pick({ job: "voice-clone", id: "qwen3-tts-1.7b" })] } as unknown as CloneModel;
    const small = { ...base, key: "qwen3-tts-0.6b", name: "Qwen3-TTS 0.6B Base", default: false } as unknown as CloneModel;
    const chosen = renderToStaticMarkup(<CloneModelPicker models={[big, small]} selected={big.key} onSelect={() => {}} onDownload={() => {}} />);
    expect(chosen).toContain(MARK);
    expect(chosen).toContain("No independent ranking");
    const other = renderToStaticMarkup(<CloneModelPicker models={[big, small]} selected={small.key} onSelect={() => {}} onDownload={() => {}} />);
    expect(other).not.toContain(MARK);
  });

  it("is under Speak's model line when the voice runs with the pick", () => {
    const model = { key: "qwen3-tts-custom-1.7b", name: "Qwen3-TTS 1.7B CustomVoice", installed: true, supported: true, sizeGb: 2.9, estimates: {}, download: { state: "idle" }, advice: [pick({ id: "qwen3-tts-custom-1.7b" })] } as unknown as VoiceModelRow;
    const voice = { id: "v", name: "Vivian", kind: "preset" } as never;
    const html = renderToStaticMarkup(<SpeakModelLine voice={voice} note={{ model, downloading: false } as never} runtime={null} onDownload={() => {}} />);
    expect(html).toContain(MARK);
    const plain = renderToStaticMarkup(<SpeakModelLine voice={voice} note={{ model: { ...model, advice: undefined }, downloading: false } as never} runtime={null} onDownload={() => {}} />);
    expect(plain).not.toContain("Recommended");
  });

  it("marks the speech to text pick in the picker, and names it with one button under another model", () => {
    const parakeet = { id: "repo/parakeet", key: "parakeet-tdt-v3", name: "Parakeet TDT 0.6B v3", sizeGb: 2.5, installed: true, default: true, advice: [pick({ job: "speech-to-text", id: "parakeet-tdt-v3", name: "Parakeet TDT 0.6B v3", reason: "Very fast. No ranking was checked for speech to text." })] } as SttModel;
    const whisper = { id: "repo/whisper", key: "whisper-base", name: "Whisper Base", sizeGb: 0.1, installed: true, default: false } as SttModel;
    const runtime = { sttModels: [parakeet, whisper], aligner: null } as unknown as VoiceRuntime;
    const changes: unknown[] = [];
    const render = (model: SttModel) =>
      renderToStaticMarkup(
        <TranscribeSettings
          runtime={runtime} options={{ model: model.id, language: "auto", translate: false, speakers: false, speakerCount: 0 }} model={model}
          canTranslate={false} findsLanguage={false} remember={false} modelSelect={{ current: null }} languageSelect={{ current: null }}
          onChange={(patch) => changes.push(patch)} onOptions={() => {}} onRemember={() => {}} onOpenModels={() => {}}
        />,
      );
    const chosen = render(parakeet);
    expect(chosen).toContain("Parakeet TDT 0.6B v3 (recommended)");
    expect(chosen).toContain(MARK);
    expect(chosen).toContain("No ranking was checked");
    const other = render(whisper);
    expect(other).not.toContain(MARK);
    expect(other).toContain("Switch to Parakeet TDT 0.6B v3");
  });
});
