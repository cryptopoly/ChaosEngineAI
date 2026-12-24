/** Pure rules for the Clone a voice panel, kept apart so they can be tested without a DOM. */

import type { VoiceErrorAction, VoiceRuntime } from "../../../types";
import { speechGpuAddonMissing, speechGpuAddonText } from "../models/voiceModelsLogic";
import type { CloneModel } from "./cloneApi";

export type CloneBasis = "own" | "permission";

export interface NewVoiceDetails {
  basis: CloneBasis | null;
  speakerName: string;
  voiceName: string;
  /** "This is my own voice, or the speaker has given me permission to clone it." */
  confirmed: boolean;
}

export const MIN_SAMPLE_S = 3;
export const MAX_SAMPLE_S = 30;
/** File types the voice sample upload takes (the microphone recording is WAV). */
export const SAMPLE_EXTENSIONS = [".wav", ".mp3", ".m4a", ".flac", ".ogg"] as const;

/** Whether a file name has one of the sample types. */
export function isSampleFile(name: string): boolean {
  const lower = name.toLowerCase();
  return SAMPLE_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

/** What still keeps Save off, in the order of the form's steps. */
export type MissingForVoice = "basis" | "confirm" | "sample" | "name" | "model";

export function missingForVoice(details: NewVoiceDetails, hasSample: boolean, modelKey: string): MissingForVoice[] {
  const missing: MissingForVoice[] = [];
  if (details.basis === null) missing.push("basis");
  if (!details.confirmed) missing.push("confirm");
  if (!hasSample) missing.push("sample");
  if (details.speakerName.trim().length === 0) missing.push("name");
  if (modelKey === "") missing.push("model");
  return missing;
}

/** A microphone recording must be 3 to 30 seconds (an uploaded file is measured by the backend). */
export function sampleLengthProblem(seconds: number | null): "short" | "long" | null {
  if (seconds == null) return null;
  if (seconds < MIN_SAMPLE_S) return "short";
  if (seconds > MAX_SAMPLE_S) return "long";
  return null;
}

/** The cloning models to offer: downloaded and able to run here, by name. */
export function offeredCloneModels(models: CloneModel[]): CloneModel[] {
  return models.filter((m) => m.supported && m.installed).sort((a, b) => a.name.localeCompare(b.name));
}

/**
 * The model the form starts on: the backend's default when it is downloaded, else the first downloaded one (a single
 * downloaded model is therefore shown selected). Null when none is downloaded: the form offers the download instead.
 */
export function pickCloneModel(models: CloneModel[]): CloneModel | null {
  const offered = offeredCloneModels(models);
  return offered.find((m) => m.default) ?? offered[0] ?? null;
}

/** The model to download when none is on disk: the default (it runs here), else the first one that does. */
export function modelToDownload(models: CloneModel[]): CloneModel | null {
  const usable = models.filter((m) => m.supported);
  return usable.find((m) => m.default) ?? usable[0] ?? null;
}

/** The id Speak and the voice list use for a cloned voice the backend just made. */
export function clonedVoiceId(voice: { id: string }): string {
  return `clone:${voice.id}`;
}

type T = (key: string, options?: Record<string, unknown>) => string;

/** Why "Clone a voice" or "Design a voice" is greyed, and the one button that fixes it (null: nothing to press). */
export interface ActionBlock {
  reason: string;
  fix: "setup" | null;
}

/**
 * The reason a voice action is unavailable, as text (not a tooltip), or null when it can be used. A PC without the
 * speech GPU add-on gets the add-on's words and a button to Voice setup; a Mac-only model gets the plain note; a
 * cloned voice that agents may not reach says so.
 */
export function cloneActionBlock(
  kind: "clone" | "design",
  state: { modelsAvailable: boolean; cloneAllowed: boolean; runtime: Pick<VoiceRuntime, "lane" | "extras"> | null | undefined },
  t: T,
): ActionBlock | null {
  if (!state.modelsAvailable) {
    if (speechGpuAddonMissing(state.runtime)) return { reason: speechGpuAddonText(t), fix: "setup" };
    return {
      reason:
        kind === "clone"
          ? t("voice.clone.macOnly", { defaultValue: "Cloning a voice needs an Apple Silicon Mac or an NVIDIA GPU." })
          : t("voice.voices.designMacOnly", { defaultValue: "Designing a voice needs an Apple Silicon Mac or an NVIDIA GPU." }),
      fix: null,
    };
  }
  if (kind === "clone" && !state.cloneAllowed) {
    return { reason: t("voice.clone.notHere", { defaultValue: "Cloned voices can only be used from the ChaosEngineAI window on this computer." }), fix: null };
  }
  return null;
}

/** What the one error button does inside the Clone a voice form; null when the form has nothing to do for it. */
export type CloneErrorFix = "retry" | "sample" | "permission" | "model" | "setup";

export function cloneErrorFix(action: VoiceErrorAction): CloneErrorFix | null {
  switch (action) {
    case "retry":
      return "retry";
    case "change-sample":
      return "sample";
    case "confirm-permission":
      return "permission";
    case "download-model":
    case "smaller-model":
    case "pick-another-model":
      return "model";
    case "install-voice-runtime":
    case "install-addon":
    case "install-ffmpeg":
    case "add-hf-token":
      return "setup";
    default:
      return null;
  }
}
