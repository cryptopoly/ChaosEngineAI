/**
 * What a brief says about the film, read from its words: a name, a shape, a resolution and a length. The start card
 * uses it to name the new project and pick its format; nothing here asks a model. No React, so the rules are
 * unit-tested directly. The name's rules are in `briefName.ts`, the length's in `briefLength.ts`.
 */
import type { StoryboardExportPreset, StoryboardOpArgs, StoryboardResolution } from "../../types";
import { MAX_PLAN_SECONDS, MIN_PLAN_SECONDS, briefSeconds } from "./briefLength";
import { briefName } from "./briefName";
import { DEFAULT_FPS, DEFAULT_RESOLUTION, newProjectDefaults } from "./formatLogic";

export interface BriefHints {
  /** The title the brief gives, else a short name from what the film is about (`briefName`). Empty when it has no whole phrase for one. */
  name: string;
  /** Null when the brief names no shape. */
  aspect: StoryboardExportPreset | null;
  /** Null when the brief names no size. */
  resolution: StoryboardResolution | null;
  /** The length asked for, in seconds; null when the brief names none. */
  seconds: number | null;
}

/** A brief is at most this long (`Prompt` in the backend's models). */
export const BRIEF_MAX = 4000;
/** Start waits for this many words. */
const MIN_WORDS = 3;

// Chinese and Japanese put no spaces between words, so what stands between two spaces there is split by the browser's
// own word rules (`Intl.Segmenter`, not in this TypeScript lib). Without them: a run of katakana is one word, other
// characters go in pairs, and letters or digits in between are one word.
interface WordSegmenter { segment(text: string): Iterable<{ isWordLike?: boolean }> }
const Segmenter = (Intl as { Segmenter?: new (locales: undefined, options: { granularity: "word" }) => WordSegmenter }).Segmenter;
const browserSegmenter = Segmenter ? new Segmenter(undefined, { granularity: "word" }) : null;
const UNSPACED = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u;
const ROUGH_WORDS =
  /[\p{Script=Katakana}ー]+|[\p{Script=Han}\p{Script=Hiragana}]{1,2}|(?:(?![\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}])[\p{L}\p{N}])+/gu;

function wordCount(text: string, segmenter: WordSegmenter | null): number {
  if (!/[\p{L}\p{N}]/u.test(text)) return 0;
  return text.trim().split(/\s+/).reduce((count, part) => {
    if (!UNSPACED.test(part)) return count + 1;
    return count + (segmenter ? [...segmenter.segment(part)].filter((word) => word.isWordLike).length : (part.match(ROUGH_WORDS) ?? []).length);
  }, 0);
}

/** Whether the brief says enough to start from. */
export function canStart(brief: string, segmenter: WordSegmenter | null = browserSegmenter): boolean {
  return wordCount(brief, segmenter) >= MIN_WORDS;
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

export function briefHints(brief: string): BriefHints {
  return { name: briefName(brief), aspect: briefAspect(brief), resolution: briefResolution(brief), seconds: briefSeconds(brief) };
}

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
    plan: { brief: text, ...(hints.seconds !== null && hints.seconds >= MIN_PLAN_SECONDS && hints.seconds <= MAX_PLAN_SECONDS ? { filmSeconds: hints.seconds } : {}) },
  };
}
