/**
 * People the shots name who are not in the cast (design review M1). A film whose shots say "Ada lifts the swarm" with
 * no Ada in the cast gets a different Ada in every picture; the Shots step and Export's check say so, with Add.
 *
 * The shots keep only their words, so a name is read from them: a capitalised word used as a name (after a word
 * mid-sentence, or with 's) that the brief names too, or that two or more shots name. A capital after a comma only
 * counts when the brief names it too, since the writer starts clauses there ("neon glow, Rain falls"); a word the
 * text also uses in lower case is a common noun ("Red" beside "red"). A line ends a sentence even without a full stop,
 * and a capital in German words says nothing, since every noun has one (SF-12). The project's own name, the cast, the places
 * and the style, and the words around them, are never names. It is a guess: it only ever adds a "worth fixing" line,
 * never stops anything.
 */
import type { StoryboardProject, StoryboardShot } from "../../../../types";

export interface UncastName {
  name: string;
  /** The shots whose words name them, in film order. */
  shotIds: string[];
}

/** Capitalised words that start or join clauses in prompts and are never a person. */
const NOT_NAMES = new Set([
  "A", "An", "The", "And", "But", "Or", "Then", "As", "At", "In", "On", "Of", "To", "With", "From", "By", "For", "Into", "Over", "Under",
  "He", "She", "They", "It", "His", "Her", "Their", "Its", "We", "You", "This", "That", "These", "Those", "There", "Here",
  "Close", "Wide", "Medium", "Slow", "Camera", "Shot", "Cut", "Scene", "Title", "End", "Opening", "Final",
  "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
  "Sun", "Moon", "Earth", "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune", "Police",
  "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December",
]);

const WORD = /\p{Lu}\p{Ll}+/gu;

function words(text: string): Set<string> {
  return new Set(text.match(WORD) ?? []);
}

/** Small German words that English and the Romance languages (as good as) never use. */
const GERMAN = new Set(["und", "der", "ein", "eine", "einen", "einem", "einer", "eines", "dem", "mit", "auf", "ist", "nicht", "sich",
  "vom", "zum", "zur", "über", "für", "wird", "aus", "vor", "bei", "nach", "hinter", "neben", "durch"]);

function isGerman(text: string): boolean {
  const all = text.toLowerCase().match(/\p{L}+/gu) ?? [];
  return all.filter((word) => GERMAN.has(word)).length >= Math.max(1, all.length * 0.05);
}

/** The capitalised words of `text` used as a name: after a lower-case word (or a comma, with `afterComma`), or
 * followed by 's. */
function usedAsName(text: string, afterComma: boolean): Set<string> {
  const out = new Set<string>();
  if (isGerman(text)) return out;
  const before = afterComma ? /(?:[\p{Ll}\p{N},;][^\S\r\n]+)(\p{Lu}\p{Ll}+)/gu : /(?:[\p{Ll}\p{N}][^\S\r\n]+)(\p{Lu}\p{Ll}+)/gu;
  for (const match of text.matchAll(before)) out.add(match[1]);
  for (const match of text.matchAll(/(\p{Lu}\p{Ll}+)['’]s\b/gu)) out.add(match[1]);
  return out;
}

function shotText(shot: Pick<StoryboardShot, "title" | "stillPrompt" | "motionPrompt">): string {
  return `${shot.title} ${shot.stillPrompt} ${shot.motionPrompt}`;
}

/** The names the shots use that the cast does not have, each with the shots that name them. */
export function uncastNames(project: Pick<StoryboardProject, "name" | "shots" | "references" | "plan">): UncastName[] {
  const brief = project.plan?.brief ?? "";
  const known = new Set<string>(words(project.name));
  const refs = [...project.references.characters, ...project.references.places, ...(project.references.styles ?? [])];
  for (const ref of refs) {
    for (const word of words(ref.name)) known.add(word);
    for (const word of words(ref.description)) known.add(word);
  }
  // Prompts only: a title is written in title case, so its capitals say nothing.
  const prompts = project.shots.map((shot) => `${shot.stillPrompt}\n${shot.motionPrompt}`);
  const asName = new Set([...usedAsName(brief, true), ...usedAsName(prompts.join("\n"), false)]);
  const inBrief = words(brief);
  const lower = new Set(([brief, ...prompts].join("\n").match(/(?<!\p{L})\p{Ll}+(?!\p{L})/gu) ?? []));
  const byName = new Map<string, string[]>();
  for (const shot of project.shots) {
    const text = shotText(shot);
    for (const word of words(text)) {
      if (NOT_NAMES.has(word) || known.has(word) || !asName.has(word) || lower.has(word.toLowerCase())) continue;
      if (!new RegExp(`(?<![\\p{L}])${word}(?![\\p{L}])`, "u").test(text)) continue;
      byName.set(word, [...(byName.get(word) ?? []), shot.id]);
    }
  }
  return [...byName.entries()]
    .filter(([word, ids]) => inBrief.has(word) || ids.length >= 2)
    .map(([name, shotIds]) => ({ name, shotIds }));
}

/** Every shot that names one of them, once, in film order. */
export function uncastShotIds(project: Pick<StoryboardProject, "shots">, names: readonly UncastName[]): string[] {
  const ids = new Set(names.flatMap((n) => n.shotIds));
  return project.shots.filter((shot) => ids.has(shot.id)).map((shot) => shot.id);
}

/** "Ada and Felix", "Ada, Felix and Ruth": the names as one phrase in the app's language. */
export function nameList(names: readonly string[], locale: string): string {
  const lists = (Intl as unknown as { ListFormat?: new (locale: string, options: object) => { format: (items: readonly string[]) => string } }).ListFormat;
  if (!lists) return names.join(", ");
  try {
    return new lists(locale, { style: "long", type: "conjunction" }).format(names);
  } catch {
    return names.join(", ");
  }
}
