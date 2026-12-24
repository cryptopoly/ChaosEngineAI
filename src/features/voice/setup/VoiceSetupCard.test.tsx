import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import type { VoiceModelRow, VoiceRuntime } from "../../../types";
import { VoiceProvider } from "../VoiceContext";
import { VoiceRuntimePanel } from "../VoicePackPanel";
import { VoiceSetupCard, type SetupCatalog } from "./VoiceSetupCard";
import type { VoicePackJob } from "./voicePackJob";

const custom: VoiceModelRow = {
  key: "qwen3-tts-custom-1.7b-cuda",
  name: "Qwen3-TTS 1.7B CustomVoice",
  summary: "",
  repo: "Qwen/x",
  sizeGb: 4.52,
  languages: "10 languages",
  default: false,
  kind: "custom",
  lanes: ["cuda"],
  capabilities: { speak: true, style: true, clone: false, design: false },
  supported: false,
  installed: false,
  download: { state: "idle", error: null },
};

function runtime(over: Partial<VoiceRuntime> = {}): VoiceRuntime {
  return {
    platform: "Windows",
    lane: "portable",
    installed: false,
    sttAvailable: false,
    ttsAvailable: false,
    ttsModelInstalled: false,
    vadAvailable: false,
    speakersAvailable: false,
    updateAvailable: false,
    sttBackend: null,
    ttsBackend: null,
    cuda: false,
    nvidiaGpu: true,
    extras: [
      { id: "kokoro", label: "Kokoro", installed: false },
      { id: "chinese", label: "Mandarin", installed: false },
      { id: "speech-gpu", label: "Speech GPU", installed: false },
      { id: "stt-gpu", label: "STT GPU", installed: false },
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

const catalog: SetupCatalog = { models: [custom], loaded: true, refresh: async () => {} };

function pack(rt: VoiceRuntime, over: Partial<VoicePackJob> = {}): VoicePackJob {
  return { job: rt.install, error: null, setError: () => {}, start: async () => true, cancel: () => {}, ...over };
}

function wrap(node: React.ReactNode, rt: VoiceRuntime) {
  return renderToStaticMarkup(
    <VoiceProvider value={{ runtime: rt, platform: "Windows", refresh: () => {}, saveSettings: async () => {}, openVoiceModels: () => {} }}>{node}</VoiceProvider>,
  );
}

describe("Voice setup card", () => {
  it("before install: every task with what it lacks, Full for this GPU preselected, and one Install", () => {
    const rt = runtime();
    const html = wrap(<VoiceSetupCard runtime={rt} pack={pack(rt)} catalog={catalog} onRuntimeChanged={() => {}} onOpenChat={() => {}} />, rt);
    for (const task of ["Quick speech", "Natural voices and style", "Clone or design a voice", "Speech to text on GPU", "Voice calls"]) expect(html).toContain(task);
    expect(html).toContain("Missing: voice runtime 2.3 GB + GPU speech part 5.7 GB + Qwen3-TTS 1.7B CustomVoice 4.5 GB");
    expect(html).toContain("Missing: voice runtime 2.3 GB. Happens in Chat");
    expect(html).toContain(">Open Chat<");
    expect(html).toMatch(/<input type="radio" name="voice-setup-preset" checked=""\/>Full for this GPU: natural voices, cloning and speech to text on the GPU, about 15.8 GB/);
    expect(html).toMatch(/<input type="radio" name="voice-setup-preset"\/>Basic: quick voices, about 2.6 GB/);
    expect(html).toContain("Install, about 15.8 GB");
    expect(html).toContain("<span class=\"disclosure__title\">Choose parts</span>");
    expect(html).toContain("Optional parts");
    expect(html).toMatch(/<input type="checkbox" checked=""\/>Natural voices, cloning and design on this GPU \(about 5.7 GB\)/);
    expect(html).toMatch(/<input type="checkbox"\/>Mandarin Chinese quick voices \(8 voices, about 60 MB\)/);
    expect(html).toContain("Natural voice model: Qwen3-TTS 1.7B CustomVoice (4.5 GB, downloads after the install)");
  });

  it("says what each part is for, and shows the step and percent on an accessible bar (B0325)", () => {
    const rt = runtime();
    const html = wrap(<VoiceSetupCard runtime={rt} pack={pack(rt)} catalog={catalog} onRuntimeChanged={() => {}} />, rt);
    expect(html).toContain("Fast voices for reading chat replies aloud and for calls.");
    expect(html).toContain("for more accurate speech to text.");
    const running = runtime({
      install: { phase: "packages", phaseLabel: "Installing speech packages", phaseIndex: 2, phaseTotal: 5, percent: 41.6, message: "", error: null, log: [], running: true, extras: ["kokoro"] },
    });
    const busy = wrap(<VoiceSetupCard runtime={running} pack={pack(running)} catalog={catalog} onRuntimeChanged={() => {}} />, running);
    expect(busy).toContain('role="progressbar"');
    expect(busy).toContain('aria-valuenow="42"');
    expect(busy).toContain("Installing speech packages (step 2 of 5) · 42%");
    // After a reload during the first install, the ticks are the parts the job is adding, not the preset's.
    expect(busy).toMatch(/<input type="checkbox" checked=""\/>Quick voices \(Kokoro/);
    expect(busy).toMatch(/<input type="checkbox"\/>Natural voices, cloning and design on this GPU/);
  });

  it("says that the install waits for a transcript, which can take longer than the install", () => {
    const running = runtime({
      install: { phase: "waiting", phaseLabel: "Waiting", phaseIndex: 3, phaseTotal: 5, percent: 40, message: "", error: null, log: [], running: true, extras: [] },
    });
    const html = wrap(<VoiceSetupCard runtime={running} pack={pack(running)} catalog={catalog} onRuntimeChanged={() => {}} />, running);
    const said = "Waiting for speech or a transcript to finish. A long transcript can take many minutes.";
    expect(html).toContain(`<span>${said}</span>`);
    expect(html).toContain(`aria-valuetext="${said}, 40%"`);
    expect(html).toContain("Cancel");
  });

  it("on a CPU-only PC: says why, offers Basic only", () => {
    const rt = runtime({ nvidiaGpu: false, extras: [{ id: "kokoro", label: "Kokoro", installed: false }] });
    const html = wrap(<VoiceSetupCard runtime={rt} pack={pack(rt)} catalog={catalog} onRuntimeChanged={() => {}} />, rt);
    expect(html).toContain("Not on this machine: needs an NVIDIA GPU that this computer does not have");
    expect(html).not.toContain("Full for this GPU");
    expect(html).toContain("Install, about 2.6 GB");
  });

  it("installed: Install what is missing with its size; the cloning model is picked on Clone a voice", () => {
    const rt = runtime({
      installed: true,
      vadAvailable: true,
      ttsModelInstalled: true,
      extras: runtime().extras.map((e) => ({ ...e, installed: e.id === "kokoro" })),
    });
    const base = { ...custom, key: "qwen3-tts-base-0.6b-cuda", name: "Qwen3-TTS 0.6B Base", kind: "base" as const, sizeGb: 2.52, capabilities: { speak: false, style: false, clone: true, design: false } };
    const html = wrap(
      <VoiceSetupCard runtime={rt} pack={pack(rt)} catalog={{ ...catalog, models: [custom, base] }} onRuntimeChanged={() => {}} onOpenClone={() => {}} />,
      rt,
    );
    expect(html).toContain("Install what is missing, 13.1 GB");
    expect(html).toContain("Missing: GPU speech part 5.7 GB + a cloning model, such as Qwen3-TTS 0.6B Base 2.5 GB");
    expect(html).not.toContain("voice-setup-preset");
    // With the parts in, only the cloning model is left: its button opens Clone a voice.
    const ready = runtime({ ...rt, extras: rt.extras.map((e) => ({ ...e, installed: true })) });
    const after = wrap(
      <VoiceSetupCard runtime={ready} pack={pack(ready)} catalog={{ ...catalog, models: [{ ...custom, installed: true }, base] }} onRuntimeChanged={() => {}} onOpenClone={() => {}} />,
      ready,
    );
    expect(after).toContain(">Choose a cloning model<");
    expect(after).not.toContain("Install what is missing");
  });

  it("after a failed install, offers Repair next to Install what is missing", () => {
    const rt = runtime({
      installed: true,
      vadAvailable: true,
      ttsModelInstalled: true,
      extras: runtime().extras.map((e) => ({ ...e, installed: e.id === "kokoro" })),
    });
    const failedJob = { ...rt.install, phase: "error", error: "pip failed" };
    const html = wrap(
      <VoiceSetupCard runtime={rt} pack={pack(rt, { job: failedJob })} catalog={catalog} onRuntimeChanged={() => {}} />,
      rt,
    );
    expect(html).toContain("Install what is missing");
    expect(html).toContain(">Repair Voice setup<");
    const healthy = wrap(<VoiceSetupCard runtime={rt} pack={pack(rt)} catalog={catalog} onRuntimeChanged={() => {}} />, rt);
    expect(healthy).not.toContain("Repair Voice setup");
  });

  it("offers the update of its own, with its size, and the model as a second choice (SND-15)", () => {
    const rt = runtime({
      platform: "Darwin", lane: "mlx", nvidiaGpu: false, installed: true, vadAvailable: true, ttsModelInstalled: true, updateAvailable: true,
      problem: { code: "torch-too-new", version: "2.16.0", message: "" },
      extras: [{ id: "kokoro", label: "Kokoro", installed: true }],
    });
    const mac = { ...catalog, models: [{ ...custom, lanes: ["mlx"] as VoiceModelRow["lanes"] }] };
    const card = (over: Partial<VoicePackJob> = {}) => wrap(<VoiceSetupCard runtime={rt} pack={pack(rt, over)} catalog={mac} onRuntimeChanged={() => {}} />, rt);
    const html = card();
    expect(html).toContain("An update is ready. It downloads only what changed, at most about 2.3 GB.");
    expect(html).toContain('<button type="button" class="primary-button">Update</button>');
    expect(html).toContain('<button type="button" class="secondary-button">Install what is missing, 4.5 GB</button>');
    expect(html).toContain("Missing: a voice runtime update");
    // A failed update is tried again with the same button; while it runs there is none.
    expect(card({ job: { ...rt.install, phase: "error", error: "x" } })).not.toContain("Repair Voice setup");
    expect(card({ job: { ...rt.install, phase: "installing", running: true } })).not.toContain(">Update<");
  });

  it("names the known cause of a failed step, with the command under Details (SND-14)", () => {
    const rt = runtime();
    const failed = (errorCode: string | null) => wrap(
      <VoiceSetupCard
        runtime={rt}
        pack={pack(rt, { job: { ...rt.install, phase: "error", error: "In English.", errorCode, errorDetails: "`pip install` exited with code 1." } })}
        catalog={catalog}
        onRuntimeChanged={() => {}}
      />,
      rt,
    );
    const html = failed("offline");
    expect(html).toContain("<p>No connection to the download server. Check the network and try again.</p>");
    expect(html).toContain("`pip install` exited with code 1.");
    expect(failed("disk-full")).toContain("<p>The disk is full. Free some space and try again.</p>");
    expect(failed("no-version")).toContain("<p>A package that this needs has no version for this computer.</p>");
    expect(failed("something newer")).toContain("<p>In English.</p>");
  });

  it("shows a failed install as one sentence with the raw text under Details", () => {
    const rt = runtime();
    const html = wrap(
      <VoiceSetupCard runtime={rt} pack={pack(rt, { error: "The install could not start.", errorDetails: "Traceback: boom" })} catalog={catalog} onRuntimeChanged={() => {}} />,
      rt,
    );
    expect(html).toContain("<p>The install could not start.</p>");
    expect(html).toContain("<summary>Details</summary>");
    expect(html).toContain("Traceback: boom");
  });
});

describe("Voice setup on Models", () => {
  it("names it Voice setup and keeps memory, Unload and Remove once installed", () => {
    const rt = runtime({
      installed: true,
      vadAvailable: true,
      ttsModelInstalled: true,
      workerPid: 12,
      inMemory: [{ lane: "tts", name: "Kokoro", peakGb: 0.87 }],
      parts: [{ id: "packages", sizeGb: 1.9 }, { id: "kokoro", sizeGb: 0.33 }, { id: "turns", sizeGb: 0.002 }, { id: "speakers", sizeGb: 0.036 }],
      extras: [{ id: "kokoro", label: "Kokoro", installed: true }],
    });
    const html = wrap(<VoiceRuntimePanel runtime={rt} pack={pack(rt)} />, rt);
    expect(html).toContain("Voice setup");
    expect(html).toContain("2.3 GB on disk: speech packages 1.9 GB, Kokoro quick voices 0.3 GB");
    expect(html).toContain("Kokoro, 0.9 GB");
    expect(html).toContain("A part installs when ticked; untick it to remove it.");
    expect(html).toContain("Remove voice runtime");
  });
});
