/**
 * What a brief says about the film, read from its words: a name, a shape, a resolution and a length. The start card
 * uses it to name the new project and pick its format; nothing here asks a model. No React, so the rules are
 * unit-tested directly. `briefSeconds` mirrors `target_seconds` in `backend_service/keep_going/project_state.py`;
 * both are held to `tests/fixtures/brief_length_cases.json`.
 */
import type { StoryboardExportPreset, StoryboardOpArgs, StoryboardResolution } from "../../types";
import { DEFAULT_FPS, DEFAULT_RESOLUTION, newProjectDefaults } from "./formatLogic";

export interface BriefHints {
  /** The first text in quotes, else the brief's first six words. Empty for an empty brief. */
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
// so an apostrophe ("the 80's", "the hero's sword") never opens one.
const QUOTED = [
  /"([^"\n]+)"/,
  /“([^”\n]+)”/,
  /«([^»\n]+)»/,
  /(?:^|[\s(])‘([^’\n]+)’(?=$|[\s).,;:!?])/,
  /(?:^|[\s(])'([^'\n]+)'(?=$|[\s).,;:!?])/,
];

function oneLine(text: string): string {
  return text.replace(/\s+/g, " ").trim().slice(0, NAME_MAX).trim();
}

/** The project's name: the first text in quotes, else the first six words without their closing punctuation. */
export function briefName(brief: string): string {
  let first: { at: number; text: string } | null = null;
  for (const pattern of QUOTED) {
    const match = pattern.exec(brief);
    const text = match ? oneLine(match[1]) : "";
    if (match && text && (first === null || match.index < first.at)) first = { at: match.index, text };
  }
  if (first) return first.text;
  const opening = oneLine(words(brief).slice(0, NAME_WORDS).join(" "));
  return opening.replace(/[\s.,;:!?]+$/, "") || opening;
}

// "Portrait", "landscape" and "square" are also plain words ("a portrait of a king", "the town square"), so they
// count only as a format: "in portrait", "square format", or standing alone between punctuation.
const FORMAT_NOUN = "(?:format|mode|orientation|video|film|clip|shape|frame|framing|aspect|ratio|crop|picture)";
function formatWord(word: string): string {
  return `\\bin\\s+${word}\\b(?!\\s+of\\b)|\\b${word}\\s+${FORMAT_NOUN}\\b|(?:^|[.,;:(])\\s*${word}\\s*(?=$|[.,;:)])`;
}
const SHAPES: [RegExp, StoryboardExportPreset][] = [
  [new RegExp(`\\b(?:9\\s*[:x]\\s*16|vertical)\\b|${formatWord("portrait")}`, "i"), "9:16"],
  // "Story", "reel" and "short" name a tall film only as nouns for one: "a short story" and "a short film" do not.
  [/\breels?\b|\bshorts\b|\b(?:as|for)\s+a\s+short(?=\s*(?:$|[.,;:)]))|\bstor(?:y|ies)\s+(?:format|posts?)\b|\bfor\s+(?:my\s+)?stories(?=\s*(?:$|[.,;:)]))/i, "9:16"],
  // A post in portrait is 4:5 unless the brief names 3:4.
  [/\b4\s*[:x]\s*5\b|\b(?:portrait|feed)\s+posts?\b(?![^]*\b3\s*[:x]\s*4\b)/i, "4:5"],
  [/\b3\s*[:x]\s*4\b/i, "3:4"],
  [new RegExp(`\\b1\\s*[:x]\\s*1\\b|${formatWord("square")}`, "i"), "1:1"],
  [new RegExp(`\\b(?:16\\s*[:x]\\s*9|widescreen)\\b|${formatWord("landscape")}`, "i"), "16:9"],
];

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
  return firstNamed(brief, SHAPES);
}

export function briefResolution(brief: string): StoryboardResolution | null {
  return firstNamed(brief, SIZES);
}

const WORD_NUMBERS: Record<string, number> = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10 };
const LENGTH = new RegExp(`\\b(\\d+(?:\\.\\d+)?|${Object.keys(WORD_NUMBERS).join("|")})\\s*-?\\s*(minutes?|mins?|seconds?|secs?|s)\\b`, "gi");
/** A shorter figure is a shot's length, not the film's. */
const MIN_FILM_SECONDS = 15;

/** The film length the brief asks for, in seconds: the largest figure of 15 s or more, or null when it names none. */
export function briefSeconds(brief: string): number | null {
  let best: number | null = null;
  for (const match of brief.matchAll(LENGTH)) {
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
