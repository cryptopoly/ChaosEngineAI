/**
 * What a brief says about the film, read from its words: a name, a shape, a resolution and a length. The start card
 * uses it to name the new project and pick its format; nothing here asks a model. No React, so the rules are
 * unit-tested directly. `briefSeconds` mirrors `target_seconds` in `backend_service/keep_going/project_state.py`;
 * both are held to `tests/fixtures/brief_length_cases.json`.
 */
import type { StoryboardExportPreset, StoryboardOpArgs, StoryboardResolution } from "../../types";
import { DEFAULT_FPS, DEFAULT_RESOLUTION, newProjectDefaults } from "./formatLogic";

export interface BriefHints {
  /** The first text in quotes, else a short name from the brief's opening words. Empty for an empty brief. */
  name: string;
  /** Null when the brief names no shape. */
  aspect: StoryboardExportPreset | null;
  /** Null when the brief names no size. */
  resolution: StoryboardResolution | null;
  /** The length asked for, in seconds; null when the brief names none. */
  seconds: number | null;
}

/** A project name is one line of at most this many characters (`Line` in the backend's models). */
export const NAME_MAX = 200;
/** A brief is at most this long (`Prompt` in the backend's models). */
export const BRIEF_MAX = 4000;
/** Words of the brief that name the project when it has no quoted title. */
const NAME_WORDS = 6;
/** Start waits for this many words. */
const MIN_WORDS = 3;

function words(text: string): string[] {
  return text.trim().split(/\s+/).filter(Boolean);
}

/** Whether the brief says enough to start from. */
export function canStart(brief: string): boolean {
  return words(brief).length >= MIN_WORDS;
}

// Straight and curly double quotes and guillemets hold a title. Single quotes do too, but only around whole words,
// so an apostrophe ("the 80's", "the hero's sword") never opens one, nor does a lone letter ("fish 'n' chips").
const QUOTED = [
  /"([^"\n]+)"/,
  /“([^”\n]+)”/,
  /«([^»\n]+)»/,
  /(?:^|[\s(])‘([^’\n]{2,})’(?=$|[\s).,;:!?])/,
  /(?:^|[\s(])'([^'\n]{2,})'(?=$|[\s).,;:!?])/,
];

function oneLine(text: string): string {
  return text.replace(/\s+/g, " ").trim().slice(0, NAME_MAX).trim();
}

// Words that start the next part of a sentence: a longer opening is cut before one ("A square 4K advert for a small
// bakery" is "A square 4K advert"). A name never ends on one of these or on an article.
const LINKS = new Set([
  "of", "for", "in", "on", "at", "by", "to", "from", "with", "without", "about", "and", "or", "but", "that", "which", "who", "where", "when",
  "while", "as", "into", "over", "under", "after", "before",
]);
const ARTICLES = new Set(["a", "an", "the", "is", "are", "its", "his", "her", "my", "our", "their"]);
const bare = (word: string) => word.toLowerCase().replace(/[^\p{L}\p{N}']/gu, "");
/** A name is six words, or up to this many when that is what it takes to reach the end of a phrase. */
const NAME_REACH = 9;

/** The opening words as a name that does not stop in the middle of a phrase. */
function openingName(said: string[]): string {
  let kept: string[] | null = said.length <= NAME_REACH ? said : null;
  for (let i = 0; i < Math.min(said.length, NAME_REACH); i += 1) {
    // After two words or more, the end of a clause ends the name; after three, so does a linking word.
    if (i >= 1 && /[.;:!?]$/.test(said[i])) { kept = said.slice(0, i + 1); break; }
    if (i >= 3 && (LINKS.has(bare(said[i])) || /,$/.test(said[i - 1]))) { kept = said.slice(0, i); break; }
  }
  kept ??= said.slice(0, NAME_WORDS);
  while (kept.length > 1 && (LINKS.has(bare(kept[kept.length - 1])) || ARTICLES.has(bare(kept[kept.length - 1])))) kept = kept.slice(0, -1);
  return kept.join(" ");
}

/**
 * The project's name: the first text in quotes, else a short neutral name from the opening words, cut where a
 * clause ends or a linking word starts the next part, never ending on "a", "for" or the like.
 */
export function briefName(brief: string): string {
  let first: { at: number; text: string } | null = null;
  for (const pattern of QUOTED) {
    const match = pattern.exec(brief);
    const text = match ? oneLine(match[1]) : "";
    if (match && text && (first === null || match.index < first.at)) first = { at: match.index, text };
  }
  if (first) return first.text;
  // Words with no letter or digit (an empty pair of quotes, a dash) are not part of a name.
  const said = words(brief).filter((word) => bare(word));
  const opening = oneLine(said.length ? openingName(said) : words(brief).slice(0, NAME_WORDS).join(" "));
  return opening.replace(/[\s.,;:!?]+$/, "") || opening;
}

// "Portrait", "landscape" and "square" are also plain words ("a portrait of a king", "the town square"), so they
// count only as a format: "in portrait", "square format", "a square 4K advert" (the word before what is being made,
// with a word or two between), or standing alone between punctuation.
const FORMAT_NOUN =
  "(?:format|mode|orientation|video|film|movie|clip|shape|frame|framing|aspect|ratio|crop|picture|advert|ad|trailer|teaser|promo|commercial|loop|reel|short|animation)";
function formatWord(word: string): string {
  return `\\bin\\s+${word}\\b(?!\\s+of\\b)|\\b${word}\\s+(?:(?!of\\b)[\\w-]+\\s+){0,2}${FORMAT_NOUN}\\b|(?:^|[.,;:(])\\s*${word}\\s*(?=$|[.,;:)])`;
}
// A ratio in figures is what was asked for, so it is read before any word: "a reel, 4:5" is 4:5.
const RATIOS: [RegExp, StoryboardExportPreset][] = [
  [/\b9\s*[:x]\s*16\b/i, "9:16"],
  [/\b4\s*[:x]\s*5\b/i, "4:5"],
  [/\b3\s*[:x]\s*4\b/i, "3:4"],
  [/\b1\s*[:x]\s*1\b/i, "1:1"],
  [/\b16\s*[:x]\s*9\b/i, "16:9"],
];
const SHAPES: [RegExp, StoryboardExportPreset][] = [
  [new RegExp(`\\bvertical\\b|${formatWord("portrait")}`, "i"), "9:16"],
  // "Story", "reel" and "short" name a tall film only as nouns for one: "a short story" and "a short film" do not.
  [/\breels?\b|\bshorts\b|\b(?:as|for)\s+a\s+short(?=\s*(?:$|[.,;:)]))|\bstor(?:y|ies)\s+(?:format|posts?)\b|\bfor\s+(?:my\s+)?stories(?=\s*(?:$|[.,;:)]))/i, "9:16"],
  // A post in portrait or for the feed is 4:5.
  [/\b(?:portrait|feed)\s+posts?\b|\bfor\s+(?:the|my|our|your|their)\s+feed\b(?!\s+(?:store|shop|mill|bin|trough|bag)s?\b)/i, "4:5"],
  [new RegExp(formatWord("square"), "i"), "1:1"],
  [new RegExp(`\\bwidescreen\\b|${formatWord("landscape")}`, "i"), "16:9"],
];
// "Shorts" and "reel" are also things in a picture: shorts someone wears, a reel of line or of film, a man who reels
// in a fish; "vertical" names a camera move and "4 x 5" a grid or a print. Those are taken out before the shape is read
// ("in shorts format" stays).
const PLAIN_USES =
  /\b(?:in|wearing|wears|wore|with|pair\s+of|his|her)\s+(?:(?!shorts\b)[\w-]+\s+){0,2}shorts\b(?!\s+(?:format|video|clip|style)s?\b)|\b(?:fishing|film|movie|tape|cotton|cable|hose|projector)\s+reels?\b|\b(?:he|she|it|who|\w+(?:man|woman))\s+reels\b|\breels\s+(?:in|up|back|from|under|with|at)\b|\bvertical(?:ly)?\s+(?:(?:camera|crane|drone)\s+)?(?:tracking|panning|pan|tilt|move|movement|climb|drop|lines?)\b|\b\d+\s*x\s*\d+\s+(?:grid|inch|cm|print|photo|tiles?|matrix)\b/gi;

const SIZES: [RegExp, StoryboardResolution][] = [
  [/\b(?:2160\s*p|4k|uhd|3840\s*x\s*2160)\b/i, "2160p"],
  [/\b(?:1440\s*p|qhd|2560\s*x\s*1440)\b/i, "1440p"],
  [/\b(?:1080\s*p|full\s*hd|fhd|1920\s*x\s*1080)\b/i, "1080p"],
  [/\b(?:720\s*p|1280\s*x\s*720)\b/i, "720p"],
  [/\b480\s*p\b/i, "480p"],
];

/** The value whose word comes first in the brief, so "a 1080p film, with a 4K poster later" is 1080p. */
function firstNamed<T>(brief: string, table: [RegExp, T][]): T | null {
  let best: { at: number; value: T } | null = null;
  for (const [pattern, value] of table) {
    const match = pattern.exec(brief);
    if (match && (best === null || match.index < best.at)) best = { at: match.index, value };
  }
  return best ? best.value : null;
}

export function briefAspect(brief: string): StoryboardExportPreset | null {
  const said = brief.replace(PLAIN_USES, " ");
  return firstNamed(said, RATIOS) ?? firstNamed(said, SHAPES);
}

export function briefResolution(brief: string): StoryboardResolution | null {
  return firstNamed(brief, SIZES);
}

const WORD_NUMBERS: Record<string, number> = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10 };
const LENGTH = new RegExp(`\\b(\\d+(?:\\.\\d+)?|${Object.keys(WORD_NUMBERS).join("|")})\\s*-?\\s*(minutes?|mins?|seconds?|secs?|s)\\b`, "gi");
// A decade is not a length: "in the 1980s", "the '70s", "late 90s", "a 90s-style advert".
const DECADE = /\b\d{4}s\b|(?:\b(?:the|early|mid|late)[\s-]+|['’])\d0s\b|\b\d0s[\s-]*(?:style|styled|era|inspired|themed|look|feel|vibe|aesthetic|music|fashion|nostalgia)\b/gi;
/** A shorter figure is a shot's length, not the film's. */
const MIN_FILM_SECONDS = 15;

/** The film length the brief asks for, in seconds: the largest figure of 15 s or more, or null when it names none. */
export function briefSeconds(brief: string): number | null {
  let best: number | null = null;
  for (const match of brief.replace(DECADE, " ").matchAll(LENGTH)) {
    const number = match[1].toLowerCase();
    const value = number in WORD_NUMBERS ? WORD_NUMBERS[number] : Number(number);
    const seconds = match[2].toLowerCase().startsWith("min") ? value * 60 : value;
    if (seconds >= MIN_FILM_SECONDS && (best === null || seconds > best)) best = seconds;
  }
  return best;
}

export function briefHints(brief: string): BriefHints {
  return { name: briefName(brief), aspect: briefAspect(brief), resolution: briefResolution(brief), seconds: briefSeconds(brief) };
}

/** `set_plan` takes a length of 5 to 600 s; a longer one named in the brief is left for the person to set. */
const MAX_PLAN_SECONDS = 600;

/**
 * What Start makes from a brief: the project's name, its format (16:9, 720p and 24 fps unless the brief names a
 * shape or a size) and the `set_plan` arguments that save the brief and the length it asks for.
 */
export function startProject(brief: string): { name: string; defaults: Record<string, unknown>; plan: StoryboardOpArgs["set_plan"] } {
  const text = brief.trim();
  const hints = briefHints(text);
  return {
    name: hints.name,
    defaults: newProjectDefaults(hints.aspect ?? "16:9", hints.resolution ?? DEFAULT_RESOLUTION, DEFAULT_FPS),
    plan: { brief: text, ...(hints.seconds !== null && hints.seconds <= MAX_PLAN_SECONDS ? { filmSeconds: hints.seconds } : {}) },
  };
}
