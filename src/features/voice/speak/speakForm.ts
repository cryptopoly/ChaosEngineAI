import { voiceStore } from "../voiceStore";

/** What is typed and chosen on Speak. It stays when another page is opened, and in this window after a reload (SND-02). */
export interface SpeakForm {
  text: string;
  /** The text that Speak again replaced, until it is brought back or dismissed. */
  replaced: string;
  /** Style text is kept per voice, so a preset's "angry" never becomes the description of a designed voice. */
  styles: Record<string, string>;
  /** Null: the speed from the voice settings, or the model's own value. */
  speed: number | null;
  pitch: number;
  seed: string;
  language: string;
  expression: number | null;
  guidance: number | null;
  designModel: string;
  cloneModel: string;
}

const KEY = "chaosengine.speakForm.v1";
const EMPTY: SpeakForm = {
  text: "", replaced: "", styles: {}, speed: null, pitch: 0, seed: "", language: "", expression: null, guidance: null, designModel: "", cloneModel: "",
};

export function readSpeakForm(): SpeakForm {
  try {
    const kept = JSON.parse(window.sessionStorage.getItem(KEY) ?? "null") as Partial<SpeakForm> | null;
    return typeof kept?.text === "string" ? { ...EMPTY, ...kept } : EMPTY;
  } catch {
    return EMPTY;
  }
}

export const speakForm = voiceStore<SpeakForm>(readSpeakForm());

export function changeSpeakForm(patch: Partial<SpeakForm>): void {
  speakForm.set((now) => ({ ...now, ...patch }));
  try {
    window.sessionStorage.setItem(KEY, JSON.stringify(speakForm.get()));
  } catch {
    // Full, or not allowed: a reload starts the form again.
  }
}

/** Speak again from the Library: its text takes the place of the one that was typed, which can be brought back. */
export function replaceSpeakText(text: string): void {
  const typed = speakForm.get().text;
  if (typed !== text) changeSpeakForm({ text, replaced: typed.trim() ? typed : "" });
}
