/**
 * The Studio Projects flow renamed the project's tabs to steps (Overview, Style, Cast, Shots, Pictures, Clips,
 * Timeline, Export) and two views (Board, Editor). A journey review (M5) found the old tab names still on screen:
 * "the Sound tab", "Open Drafts", "Check before export", "Plan the shots". This test fails if an English studio string
 * names an old tab again, in the source catalogue or in a `defaultValue` the code falls back to.
 */
import { describe, expect, it } from "vitest";
import studio from "../en/studio.json";

/** Every app source file, as text (tests left out). */
const sources = import.meta.glob(["../../**/*.{ts,tsx}", "!../../**/__tests__/**", "!../../**/*.test.{ts,tsx}"], {
  query: "?raw", import: "default", eager: true,
}) as Record<string, string>;

/** "the Sound tab", "the Drafts tab", "on the Plan tab"... */
const OLD_TAB = /\b(Look|Drafts|Final|Sound|Check|Plan|Storyboard|Mixer) tab\b/;
/** The old tabs named as places to go: "Open Drafts", "Open in Drafts", "Open Sound", "Open in Storyboard". */
const OLD_NAMES = [
  /\bOpen (in )?(Drafts|Sound|Mixer|Storyboard|Look|Final|Check|Plan)\b/,
  /\b(on|in) (the )?(Drafts|Mixer|Storyboard)\b/,
  /^Check before export$/,
  /^Plan the shots$/,
  /\bevery tab works\b/,
];

function strings(node: unknown, path: string[] = []): Array<[string, string]> {
  if (typeof node === "string") return [[path.join("."), node]];
  if (node && typeof node === "object") return Object.entries(node).flatMap(([key, value]) => strings(value, [...path, key]));
  return [];
}

function oldName(text: string): boolean {
  return OLD_TAB.test(text) || OLD_NAMES.some((pattern) => pattern.test(text));
}

describe("no old tab names in the studio's English strings", () => {
  it("the catalogue names the steps, not the old tabs", () => {
    const found = strings(studio).filter(([, text]) => oldName(text)).map(([key, text]) => `${key}: ${text}`);
    expect(found).toEqual([]);
  });

  it("no defaultValue in the code names the old tabs", () => {
    expect(Object.keys(sources).length).toBeGreaterThan(100);
    const found: string[] = [];
    for (const [file, text] of Object.entries(sources)) {
      for (const match of text.matchAll(/defaultValue:\s*"((?:[^"\\]|\\.)*)"/g)) {
        if (oldName(match[1])) found.push(`${file}: ${match[1]}`);
      }
    }
    expect(found).toEqual([]);
  });

  it("the patterns catch the strings the review found", () => {
    for (const text of ["More sound controls on the Sound tab", "Open Drafts", "Open in Drafts", "Check before export", "Plan the shots",
      "Unlock it on the Drafts tab to rework it.", "every tab works by hand", "Open in Storyboard"]) {
      expect(oldName(text), text).toBe(true);
    }
    for (const text of ["Open Timeline", "Open Export", "Suggest shots", "on the Clips step", "Drafts with clips"]) {
      expect(oldName(text), text).toBe(false);
    }
  });
});
