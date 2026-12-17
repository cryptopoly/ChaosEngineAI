/**
 * One voice per character (B1489), pure: the voice each line is spoken with (its speaker's, else the film's narrator
 * voice), whether a line is spoken, stale (its speaker now has another voice) or not spoken yet, the lines left, and
 * the line a character's "Hear it" reads. `storyboard/spoken.py` reads the same rules.
 */
import type { StoryboardProject, StoryboardReference, StoryboardShot, StoryboardSpokenLine, StoryboardTake } from "../../../types";
import { castInShot, castOutOf } from "../castLock";

/** "Describe a voice" (`voice_speak.DESIGN_VOICE`): spoken from the character's voice words. */
export const DESIGN_VOICE = "design";

export type LineState = "spoken" | "stale" | "unspoken" | "inClip";

type ShotLike = Pick<StoryboardShot, "lines" | "takes" | "activeTake" | "referenceImages" | "startFrom" | "holdStill" | "vocalClip" | "castOut">;

const activeTake = (shot: Pick<StoryboardShot, "takes" | "activeTake">): StoryboardTake | undefined =>
  shot.takes.find((take) => take.id === shot.activeTake);

/** D0260: the shot's clip is made here by a clip model (not imported, held or lip-synced). Mirrors `clip_lines.can_say`. */
export function clipCanSay(shot: Pick<StoryboardShot, "startFrom" | "holdStill" | "vocalClip">): boolean {
  return shot.startFrom !== "upload" && !shot.holdStill && !shot.vocalClip;
}

/** D0260: the clip in use says this line itself (it was made to say these words, and the line was not moved to a
 * voice since). Mirrors `clip_lines.carried`. */
export function lineCarried(shot: Pick<StoryboardShot, "takes" | "activeTake">, line: StoryboardSpokenLine): boolean {
  const take = activeTake(shot);
  if (line.useVoice || !take?.clip || !take.speech) return false;
  return take.speech.lines.some((said) => said.id === line.id && said.text === line.text);
}

/** D0260: the line is (or will be) said by the clip: it carries it, or its clip is still to be made and its speaker is
 * in the picture. Mirrors `clip_lines.in_clip`; a clip model with no sound turns these back to a voice once made. */
export function lineInClip(project: Pick<StoryboardProject, "references">, shot: ShotLike, line: StoryboardSpokenLine): boolean {
  if (lineCarried(shot, line)) return true;
  if (activeTake(shot)?.clip || line.useVoice || !line.speaker || !clipCanSay(shot)) return false;
  return castInShot(project.references.characters, { referenceImages: shot.referenceImages, leftOut: castOutOf(shot) })
    .some((ref) => ref.id === line.speaker);
}

/** D0260: the lines the clip in use was heard not to say (kept after one remake). Mirrors `clip_lines.mismatched`. */
export function linesUnheard(shot: Pick<StoryboardShot, "lines" | "takes" | "activeTake">): StoryboardSpokenLine[] {
  const take = activeTake(shot);
  if (!take?.speech || take.speech.ok !== false) return [];
  return (shot.lines ?? []).filter((line) => lineCarried(shot, line));
}

/** The voice a line is spoken with: its speaker's, else the narrator's (the film's voice); null when neither is set. */
export function voiceForLine(project: Pick<StoryboardProject, "references" | "defaults">, line: Pick<StoryboardSpokenLine, "speaker">): string | null {
  if (line.speaker) {
    const ref = project.references.characters.find((r) => r.id === line.speaker);
    if (ref?.voice) return ref.voice;
  }
  return project.defaults.voice ?? null;
}

export function lineState(project: Pick<StoryboardProject, "references" | "defaults" | "audio">, line: StoryboardSpokenLine, shot?: ShotLike): LineState {
  if (shot && lineInClip(project, shot, line)) return "inClip";
  const clip = line.clipId ? project.audio.find((a) => a.id === line.clipId) : undefined;
  if (!clip || clip.status === "missing") return "unspoken";
  const speaker = line.speaker ? project.references.characters.find((r) => r.id === line.speaker) : undefined;
  if (speaker && !speaker.voice) return "stale";
  const voice = voiceForLine(project, line);
  return voice !== null && voice !== line.voiceUsed ? "stale" : "spoken";
}

export function allLines(project: Pick<StoryboardProject, "shots">): Array<{ shot: StoryboardShot; line: StoryboardSpokenLine }> {
  return [...project.shots].sort((a, b) => a.order - b.order).flatMap((shot) => (shot.lines ?? []).map((line) => ({ shot, line })));
}

/** Lines that need speaking by a voice (never spoken, or spoken with another voice than their speaker has now); a
 * line the clip says (D0260) is not one of them. */
export function linesLeft(project: StoryboardProject): number {
  return allLines(project).filter(({ shot, line }) => {
    const state = lineState(project, line, shot);
    return state !== "spoken" && state !== "inClip";
  }).length;
}

/** D0260: lines the clips say themselves, or will once made. */
export function linesInClip(project: StoryboardProject): number {
  return allLines(project).filter(({ shot, line }) => lineInClip(project, shot, line)).length;
}

/** Characters who can speak a line: the filled cast, in order. */
export function speakers(project: Pick<StoryboardProject, "references">): StoryboardReference[] {
  return project.references.characters.filter((r) => Boolean(r.name.trim() || r.description.trim() || r.images.length));
}

/** What "Hear it" reads for a character: their first line in the film, else a plain hello with their name. */
export function sampleLine(project: Pick<StoryboardProject, "shots">, ref: Pick<StoryboardReference, "id" | "name">, hello: string): string {
  const first = allLines(project as StoryboardProject).find(({ line }) => line.speaker === ref.id);
  return first?.line.text ?? hello;
}

/** The characters who speak and have no voice yet. */
export function speakersWithoutVoice(project: StoryboardProject): StoryboardReference[] {
  const talking = new Set(allLines(project).map(({ line }) => line.speaker).filter(Boolean));
  return project.references.characters.filter((r) => talking.has(r.id) && !r.voice);
}

/** Bug N: a character's lines moved to a voice that their clip could say instead (they are in the picture), by shot:
 * "Keep {name}'s lines in the clip" moves them back. */
export function linesBackToClip(project: StoryboardProject, refId: string): Array<{ shotId: string; lineIds: string[] }> {
  const out: Array<{ shotId: string; lineIds: string[] }> = [];
  for (const shot of [...project.shots].sort((a, b) => a.order - b.order)) {
    const ids = (shot.lines ?? [])
      .filter((line) => line.speaker === refId && line.useVoice && lineInClip(project, shot, { ...line, useVoice: false }))
      .map((line) => line.id);
    if (ids.length) out.push({ shotId: shot.id, lineIds: ids });
  }
  return out;
}

/** Two characters sharing one voice: the names, so the Cast step can say so. */
export function sharedVoices(project: Pick<StoryboardProject, "references">): string[][] {
  const by = new Map<string, string[]>();
  for (const ref of project.references.characters) {
    // "Describe a voice" is made from each character's own words, so two of them do not share one.
    if (!ref.voice || ref.voice === DESIGN_VOICE) continue;
    by.set(ref.voice, [...(by.get(ref.voice) ?? []), ref.name.trim() || ref.id]);
  }
  return [...by.values()].filter((names) => names.length > 1);
}
