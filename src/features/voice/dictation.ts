import { useEffect, useRef } from "react";
import { transcribeBlob, type TranscribeOptions } from "../../api/voice";
import { keepPage } from "./keepPage";
import type { Recording } from "./recorder";
import { describeVoiceError, type VoiceErrorView } from "./voiceErrorText";
import { useVoiceStore, voiceStore } from "./voiceStore";

/**
 * What was dictated into Chat, from the end of a recording until its text is in the message box (SND-08). It lives
 * outside the page: leaving Chat meanwhile loses neither the audio nor its text.
 */
export interface DictationState {
  phase: "idle" | "transcribing" | "failed";
  /** Why the text did not come; the audio is kept. */
  error: VoiceErrorView | null;
  /** The last recording had no words in it. */
  heardNothing: boolean;
}

export interface MessageBox {
  onTranscript: (text: string) => void;
  /** Sends the message, when the person has that turned on. */
  onAutoSend: () => void;
}

const IDLE: DictationState = { phase: "idle", error: null, heardNothing: false };
const store = voiceStore<DictationState>(IDLE);

/** Recordings without their text yet, and the box that a message may be sent from without being looked at first. */
let waiting: Array<{ blob: Blob; sendFrom: MessageBox | null }> = [];
let texts: string[] = [];
let box: MessageBox | null = null;

export async function transcribeDictation({ blob, end }: Recording, options: TranscribeOptions): Promise<void> {
  waiting = [...waiting, { blob, sendFrom: end === "left" ? null : box }];
  await retryDictation(options);
}

export async function retryDictation(options: TranscribeOptions): Promise<void> {
  if (store.get().phase === "transcribing") return;
  store.set({ ...IDLE, phase: "transcribing" });
  keepPage("dictation", true);
  let heardNothing = false;
  try {
    while (waiting.length > 0) {
      const { blob, sendFrom } = waiting[0];
      const text = (await transcribeBlob(blob, "dictation.wav", options)).text.trim();
      waiting = waiting.slice(1);
      heardNothing = !text;
      if (text) deliver(text, sendFrom);
    }
    store.set({ ...IDLE, heardNothing });
    keepPage("dictation", texts.length > 0);
  } catch (err) {
    store.set({ ...IDLE, phase: "failed", error: describeVoiceError(err) });
  }
}

/** The person does not want the text of the recordings that failed, or has read the note. */
export function dismissDictation(): void {
  if (store.get().phase === "transcribing") return;
  waiting = [];
  store.set(IDLE);
  keepPage("dictation", texts.length > 0);
}

function deliver(text: string, sendFrom: MessageBox | null): void {
  if (!box) {
    texts = [...texts, text];
    return;
  }
  box.onTranscript(text);
  if (box === sendFrom) box.onAutoSend();
}

/** The dictation of the message box that is on the page; text that came while there was none arrives with it. */
export function useDictation(current: MessageBox): DictationState {
  const latest = useRef(current);
  latest.current = current;
  useEffect(() => {
    const mine: MessageBox = {
      onTranscript: (text) => latest.current.onTranscript(text),
      onAutoSend: () => latest.current.onAutoSend(),
    };
    box = mine;
    if (texts.length > 0) {
      const held = texts.join(" ");
      texts = [];
      mine.onTranscript(held);
      keepPage("dictation", waiting.length > 0);
    }
    return () => {
      if (box === mine) box = null;
    };
  }, []);
  return useVoiceStore(store);
}
