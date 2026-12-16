/**
 * One voice per character (B1489), pure: the voice each line is spoken with (its speaker's, else the film's narrator
 * voice), whether a line is spoken, stale (its speaker now has another voice) or not spoken yet, the lines left, and
 * the line a character's "Hear it" reads. `storyboard/spoken.py` reads the same rules.
 */
import type { StoryboardProject, StoryboardReference, StoryboardShot, StoryboardSpokenLine } from "../../../types";

export type LineState = "spoken" | "stale" | "unspoken";

/** The voice a line is spoken with: its speaker's, else the narrator's (the film's voice); null when neither is set. */
export function voiceForLine(project: Pick<StoryboardProject, "references" | "defaults">, line: Pick<StoryboardSpokenLine, "speaker">): string | null {
  if (line.speaker) {
    const ref = project.references.characters.find((r) => r.id === line.speaker);
    if (ref?.voice) return ref.voice;
  }
  return project.defaults.voice ?? null;
}

export function lineState(project: Pick<StoryboardProject, "references" | "defaults" | "audio">, line: StoryboardSpokenLine): LineState {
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

/** Lines that need speaking (never spoken, or spoken with another voice than their speaker has now). */
export function linesLeft(project: StoryboardProject): number {
  return allLines(project).filter(({ line }) => lineState(project, line) !== "spoken").length;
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

/** Two characters sharing one voice: the names, so the Cast step can say so. */
export function sharedVoices(project: Pick<StoryboardProject, "references">): string[][] {
  const by = new Map<string, string[]>();
  for (const ref of project.references.characters) {
    if (!ref.voice) continue;
    by.set(ref.voice, [...(by.get(ref.voice) ?? []), ref.name.trim() || ref.id]);
  }
  return [...by.values()].filter((names) => names.length > 1);
}
