/**
 * The Shots step's shot list checks (B1488) in words: one short sentence per note and the label of its fix. The
 * checks themselves are the backend's (`storyboard/shot_checks.py`); this only words them.
 */
import type { ShotCheckNote, ShotSize } from "../../../../api/storyboardChecks";
import type { StoryboardProject } from "../../../../types";

type T = (key: string, options: Record<string, unknown> & { defaultValue: string }) => string;

/** The most "Keep as is" keys a project keeps (`MAX_CHECKS_KEPT`); the oldest go first. */
export const MAX_CHECKS_KEPT = 500;

export function sizeName(size: ShotSize | undefined, t: T): string {
  switch (size) {
    case "extreme-close": return t("flow.checks.size.extremeClose", { defaultValue: "extreme close-up" });
    case "medium-close": return t("flow.checks.size.mediumClose", { defaultValue: "medium close-up" });
    case "close": return t("flow.checks.size.close", { defaultValue: "close-up" });
    case "over-shoulder": return t("flow.checks.size.overShoulder", { defaultValue: "over-the-shoulder shot" });
    case "insert": return t("flow.checks.size.insert", { defaultValue: "detail shot" });
    case "full": return t("flow.checks.size.full", { defaultValue: "full shot" });
    case "wide": return t("flow.checks.size.wide", { defaultValue: "wide shot" });
    default: return t("flow.checks.size.medium", { defaultValue: "medium shot" });
  }
}

function numberOf(project: StoryboardProject, shotId: string): number {
  return project.shots.findIndex((s) => s.id === shotId) + 1;
}

function castNames(project: StoryboardProject, ids: string[] | undefined): string {
  const names = (ids ?? []).map((id) => project.references.characters.find((r) => r.id === id)?.name.trim()).filter(Boolean);
  return names.join(", ");
}

const words = (note: ShotCheckNote) => (note.words ?? []).map((w) => `"${w}"`).join(", ");

export function noteText(note: ShotCheckNote, project: StoryboardProject, t: T): string {
  switch (note.code) {
    case "equal-run":
      return t("flow.checks.equalRun", {
        defaultValue: "Shots {from} to {to} are all {seconds} s. Uneven lengths cut together better.",
        from: numberOf(project, note.shotIds[0]), to: numberOf(project, note.shotIds[note.shotIds.length - 1]), seconds: note.seconds ?? 0,
      });
    case "same-size":
      return t("flow.checks.sameSize", {
        defaultValue: "{names} again at the same size ({size}) as in the shot before. A new size keeps the cut from jumping.",
        names: castNames(project, note.cast) || t("flow.checks.samePerson", { defaultValue: "The same person" }),
        size: sizeName(note.size, t),
      });
    case "long":
      return note.speech
        ? t("flow.checks.longSpeech", { defaultValue: "{seconds} s is long. With speech, keep a shot to about {limit} s.", seconds: note.seconds ?? 0, limit: note.limit ?? 8 })
        : t("flow.checks.long", { defaultValue: "{seconds} s is long. Video models hold up best to about {limit} s a shot.", seconds: note.seconds ?? 0, limit: note.limit ?? 5 });
    case "text":
      return t("flow.checks.text", { defaultValue: "Readable text ({words}) often comes out garbled. Leave it out of the shot.", words: words(note) });
    case "fight":
      return t("flow.checks.fight", { defaultValue: "Fights and people carried ({words}) often go wrong. Show the moment before or after.", words: words(note) });
    case "hand-over":
      return t("flow.checks.handOver", { defaultValue: "Things passed from hand to hand ({words}) often go wrong. Show it already in the other hand.", words: words(note) });
  }
}

export function fixLabel(note: ShotCheckNote, t: T): string | null {
  const fix = note.fix;
  if (!fix) return null;
  if (fix.kind === "rewrite") return t("flow.checks.fixRewrite", { defaultValue: "Rewrite with the writer" });
  if (fix.kind === "edit") return t("flow.checks.fixSize", { defaultValue: "Make it a {size}", size: sizeName(note.newSize, t) });
  if (note.code === "long") return t("flow.checks.fixShorten", { defaultValue: "Shorten to {n} s", n: note.limit ?? 5 });
  return t("flow.checks.fixVary", { defaultValue: "Vary the lengths" });
}

/** `flow.checksKept` with this key added (the newest kept last, at most `MAX_CHECKS_KEPT`). */
export function keptWith(project: StoryboardProject, key: string): string[] {
  const kept = (project.flow?.checksKept ?? []).filter((k) => k !== key);
  return [...kept, key].slice(-MAX_CHECKS_KEPT);
}

/** The notes that sit on each shot, by shot id. */
export function notesByShot(notes: ShotCheckNote[]): Map<string, ShotCheckNote[]> {
  const out = new Map<string, ShotCheckNote[]>();
  for (const note of notes) out.set(note.at, [...(out.get(note.at) ?? []), note]);
  return out;
}
