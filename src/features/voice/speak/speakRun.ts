/**
 * The speech that is being made and the clips of this session. It lives outside the page: opening another page stops
 * nothing (SND-02), and the finished parts of a long text are kept after a failure or Cancel (SND-05).
 */
import i18next from "i18next";
import { cancelSpeak, newRunId, saveSpeech, speakVoice } from "../../../api/voice";
import type { SpeakBody, SpeakResult, VoiceEntryKind } from "../../../types";
import { keepPage } from "../keepPage";
import { joinWavs, splitSpeech, type SpeechPart } from "../studio/speech";
import { describeVoiceError, type VoiceErrorView } from "../voiceErrorText";
import { voiceStore } from "../voiceStore";
import type { SpeakOutput } from "./SpeakResultRow";
import { addRecent } from "./speakLogic";

/** What a run speaks and how. A run that goes on after a stop keeps all of it. */
export interface SpeakPlan {
  parts: SpeechPart[];
  text: string;
  /** Voice, style, seed and model settings, the same for every part. */
  body: Omit<SpeakBody, "text" | "runId"> & { speed: number };
  voiceName: string;
  voiceKind: VoiceEntryKind;
}

export interface SpeakRun {
  plan: SpeakPlan;
  /** The finished parts. */
  done: Array<{ wav: ArrayBuffer; durationS: number }>;
  running: boolean;
  runId: string;
  /** Why it stopped; null while it runs and after Cancel. */
  error: VoiceErrorView | null;
  notes: string[];
  last: SpeakResult | null;
}

export const speakRun = voiceStore<SpeakRun | null>(null);
export const speakClips = voiceStore<SpeakOutput[]>([]);
/** What the last run said when it left nothing to go on with, and notes about the last clip. */
export const speakMessage = voiceStore<{ error: VoiceErrorView | null; notes: string[] }>({ error: null, notes: [] });

let abort = new AbortController();

const keep = () => keepPage("speech", speakRun.get() !== null || speakClips.get().some((clip) => !clip.libraryId));
speakRun.subscribe(keep);
speakClips.subscribe(keep);

const MAX_SEED = 2 ** 31 - 1;

/** One seed for all parts of a run, so a designed voice stays the same speaker (SND-06). The quick voices have none. */
export function runSeed(chosen: string, kind: VoiceEntryKind): number | null {
  if (kind === "builtin") return null;
  const seed = Number(chosen);
  if (chosen.trim() !== "" && Number.isFinite(seed)) return Math.max(0, Math.min(MAX_SEED, Math.floor(seed)));
  return crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;
}

/**
 * What a stopped run goes on with: the text as it stands now while it still begins with the finished parts, so a part
 * that cannot be spoken can be changed first; else the text it was started with.
 */
export function partsToGoOn(run: SpeakRun, text: string): { parts: SpeechPart[]; text: string } {
  const parts = splitSpeech(text);
  return run.done.every((_, i) => parts[i]?.text === run.plan.parts[i].text) ? { parts, text } : run.plan;
}

export async function startSpeak(plan: SpeakPlan): Promise<void> {
  if (speakRun.get()?.running) return;
  // Finished parts of an earlier run are not thrown away by a new one.
  const kept = finishedParts();
  if (kept) addClip({ ...kept, libraryId: null });
  await speakFrom({ plan, done: [], running: true, runId: newRunId(), error: null, notes: [], last: null });
}

/** Go on from the first part that is not finished. */
export async function continueSpeak(text: string): Promise<void> {
  const run = speakRun.get();
  if (!run || run.running) return;
  await speakFrom({ ...run, plan: { ...run.plan, ...partsToGoOn(run, text) }, running: true, runId: newRunId(), error: null });
}

export function cancelSpeakRun(): void {
  const run = speakRun.get();
  if (!run?.running) return;
  abort.abort();
  void cancelSpeak(run.runId); // the abort alone leaves the backend job running
}

/** Make a clip of the parts that are finished. */
export async function saveFinishedParts(): Promise<void> {
  const run = speakRun.get();
  const kept = finishedParts();
  if (!run || !kept) return;
  speakRun.set(null);
  await saveClip(kept, null, run.notes);
}

export function dropFinishedParts(): void {
  if (!speakRun.get()?.running) speakRun.set(null);
}

async function speakFrom(first: SpeakRun): Promise<void> {
  abort = new AbortController();
  const { signal } = abort;
  let run = first;
  speakRun.set(run);
  speakMessage.set({ error: null, notes: [] });
  try {
    while (run.done.length < run.plan.parts.length) {
      const result = await speakVoice({ ...run.plan.body, text: run.plan.parts[run.done.length].text, runId: run.runId }, signal);
      run = {
        ...run,
        done: [...run.done, { wav: base64ToBytes(result.audio).buffer, durationS: result.durationS }],
        notes: [...new Set([...run.notes, ...result.notes])],
        last: result,
      };
      speakRun.set(run);
    }
  } catch (err) {
    const error = signal.aborted ? null : describeVoiceError(err);
    if (run.done.length > 0) {
      speakRun.set({ ...run, running: false, error });
    } else {
      speakRun.set(null);
      speakMessage.set({ error, notes: [] });
    }
    return;
  }
  try {
    const clip = finishedParts();
    if (clip) await saveClip(clip, run.last?.libraryId ?? null, run.notes);
  } catch (err) {
    speakMessage.set({ error: describeVoiceError(err), notes: run.notes });
  }
  speakRun.set(null);
}

type NewClip = Omit<SpeakOutput, "url" | "libraryId">;

/** One clip of the parts that are finished; null when there are none. */
function finishedParts(): NewClip | null {
  const run = speakRun.get();
  if (!run?.last || run.done.length === 0) return null;
  const { plan, done, last } = run;
  const parts = plan.parts.slice(0, done.length);
  const whole = done.length === plan.parts.length;
  const joined =
    done.length === 1
      ? { blob: new Blob([done[0].wav], { type: "audio/wav" }), durationS: done[0].durationS }
      : joinWavs(done.map((part) => part.wav), parts.map((part, i) => (i < parts.length - 1 ? part.gapAfter : 0)));
  return {
    ...joined,
    text: whole ? plan.text : parts.map((part) => part.text).join("\n\n"),
    voice: plan.body.voice,
    voiceName: plan.voiceName,
    voiceKind: plan.voiceKind,
    speed: plan.body.speed,
    cloned: last.clonedVoice,
    // What the backend says it used; an older one says nothing, and used what it was given.
    seed: last.seed === undefined ? (plan.body.seed ?? null) : last.seed,
  };
}

/**
 * Every result goes to the Library (cloned speech is filed by the backend already). A failed save keeps the clip here
 * with Save to Library offered again.
 */
async function saveClip(clip: NewClip, filedAs: string | null, notes: string[]): Promise<void> {
  let libraryId = filedAs;
  if (!libraryId) {
    try {
      libraryId = (await saveSpeech(clip.blob, clip)).id;
    } catch (err) {
      notes = [
        ...notes,
        i18next.t("studio:voice.speak.autosaveFailed", {
          defaultValue: "The clip could not be saved to the Library ({error}). Use Save to Library to try again.",
          error: describeVoiceError(err).sentence.replace(/[.。]$/, ""),
        }),
      ];
    }
  }
  addClip({ ...clip, libraryId });
  speakMessage.set((now) => ({ ...now, notes }));
}

function addClip(clip: Omit<SpeakOutput, "url">): void {
  const { list, dropped } = addRecent(speakClips.get(), { ...clip, url: URL.createObjectURL(clip.blob) });
  for (const old of dropped) URL.revokeObjectURL(old.url);
  speakClips.set(list);
}

export function clipSaved(url: string, libraryId: string): void {
  speakClips.set((all) => all.map((clip) => (clip.url === url ? { ...clip, libraryId } : clip)));
}

function base64ToBytes(data: string): Uint8Array<ArrayBuffer> {
  const binary = atob(data);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}
