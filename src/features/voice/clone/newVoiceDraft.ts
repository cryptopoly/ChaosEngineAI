import { keepPage } from "../keepPage";
import { describeVoiceError, type VoiceErrorView } from "../voiceErrorText";
import { voiceStore } from "../voiceStore";
import { createClonedVoice, type ClonedVoice } from "./cloneApi";
import type { CloneBasis, NewVoiceDetails } from "./cloneLogic";

/**
 * The New cloned voice form: what was filled in, the sample and the saving. It stays while other pages are open, until
 * the voice is saved (SND-02).
 */
export interface NewVoiceDraft {
  details: NewVoiceDetails;
  sampleText: string;
  /** The one sample: a chosen file or a recording. */
  file: File | null;
  recording: { blob: Blob; url: string; seconds: number } | null;
  /** The chosen model; "" for the default. */
  model: string;
  saving: boolean;
  error: VoiceErrorView | null;
  /** The voice that was just made from this form. */
  saved: ClonedVoice | null;
}

const EMPTY: NewVoiceDraft = {
  details: { basis: null, speakerName: "", voiceName: "", confirmed: false },
  sampleText: "",
  file: null,
  recording: null,
  model: "",
  saving: false,
  error: null,
  saved: null,
};

export const newVoiceDraft = voiceStore<NewVoiceDraft>(EMPTY);

export function hasNewVoiceDraft(): boolean {
  return newVoiceDraft.get() !== EMPTY;
}

export function changeNewVoice(patch: Partial<NewVoiceDraft>): void {
  newVoiceDraft.set((now) => ({ ...now, ...patch }));
}

/** One sample at a time: a file replaces a recording and the other way round. */
export function setSample(file: File | null, recorded: { blob: Blob; seconds: number } | null = null): void {
  const { recording } = newVoiceDraft.get();
  if (recording) URL.revokeObjectURL(recording.url);
  changeNewVoice({
    file,
    recording: recorded ? { ...recorded, url: URL.createObjectURL(recorded.blob) } : null,
    error: null,
  });
  keepPage("voice-sample", recorded !== null);
}

export function clearNewVoice(saved: ClonedVoice | null = null): void {
  setSample(null);
  newVoiceDraft.set(saved ? { ...EMPTY, saved } : EMPTY);
}

export async function saveNewVoice(model: string): Promise<void> {
  const { details, file, recording, sampleText, saving } = newVoiceDraft.get();
  const sample = file ?? recording?.blob;
  if (!sample || !details.basis || saving) return;
  changeNewVoice({ saving: true, error: null });
  try {
    const voice = await createClonedVoice({
      speakerName: details.speakerName.trim(),
      basis: details.basis as CloneBasis,
      name: details.voiceName.trim() || details.speakerName.trim(),
      sample,
      sampleName: file ? file.name : "recording.wav",
      referenceText: sampleText.trim(),
      model,
    });
    clearNewVoice(voice);
  } catch (err) {
    changeNewVoice({ saving: false, error: describeVoiceError(err) });
  }
}
