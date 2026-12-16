import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { ShotCheckNote } from "../../../../../api/storyboardChecks";
import type { StoryboardProject, StoryboardShot } from "../../../../../types";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import type { UseStoryboardResult } from "../../../useStoryboard";
import { fixLabel, keptWith, MAX_CHECKS_KEPT, noteText, notesByShot } from "../checksLogic";
import { ShotChecks } from "../ShotChecks";

// The words the step shows for the shot list checks (B1488): the checks are the backend's.
const t = (_key: string, options: Record<string, unknown> & { defaultValue: string }) =>
  options.defaultValue.replace(/\{(\w+)\}/g, (_m, name: string) => String(options[name]));

function shot(id: string): StoryboardShot {
  return { id, title: "", stillPrompt: "", motionPrompt: "", seconds: 4 } as StoryboardShot;
}

function project(kept: string[] = []): StoryboardProject {
  return {
    id: "0123456789abcdef", revision: 3, shots: ["a", "b", "c", "d"].map(shot),
    references: { characters: [{ id: "mia", name: "Mia", images: [] }], places: [], styles: [] },
    flow: { step: "shots", styleSkipped: false, castSkipped: false, checksKept: kept },
  } as unknown as StoryboardProject;
}

const note = (extra: Partial<ShotCheckNote> & Pick<ShotCheckNote, "code" | "at">): ShotCheckNote => ({
  key: `${extra.code}:${extra.at}`, shotIds: [extra.at], fix: null, ...extra,
});

describe("shot list check words", () => {
  it("names the shots of an equal run by number and the person at the same size", () => {
    const p = project();
    expect(noteText(note({ code: "equal-run", at: "b", shotIds: ["b", "c", "d"], seconds: 5 }), p, t))
      .toBe("Shots 2 to 4 are all 5 s. Uneven lengths cut together better.");
    expect(noteText(note({ code: "same-size", at: "b", size: "close", newSize: "medium", cast: ["mia"] }), p, t))
      .toBe("Mia again at the same size (close-up) as in the shot before. A new size keeps the cut from jumping.");
  });

  it("gives the limit of a long shot, longer with speech", () => {
    expect(noteText(note({ code: "long", at: "a", seconds: 9, limit: 5 }), project(), t)).toContain("about 5 s a shot");
    expect(noteText(note({ code: "long", at: "a", seconds: 10, limit: 8, speech: true }), project(), t)).toContain("With speech");
  });

  it("quotes the words that set off a risky note", () => {
    expect(noteText(note({ code: "fight", at: "a", words: ["fight", "punches"] }), project(), t))
      .toBe('Fights and people carried ("fight", "punches") often go wrong. Show the moment before or after.');
  });

  it("labels each fix", () => {
    expect(fixLabel(note({ code: "text", at: "a" }), t)).toBeNull();
    expect(fixLabel(note({ code: "text", at: "a", fix: { kind: "rewrite", shotId: "a", ask: "x" } }), t)).toBe("Rewrite with the writer");
    expect(fixLabel(note({ code: "same-size", at: "a", newSize: "wide", fix: { kind: "edit", shotId: "a", stillPrompt: "x" } }), t)).toBe("Make it a wide shot");
    expect(fixLabel(note({ code: "long", at: "a", limit: 5, fix: { kind: "lengths", seconds: { a: 5 } } }), t)).toBe("Shorten to 5 s");
    expect(fixLabel(note({ code: "equal-run", at: "a", fix: { kind: "lengths", seconds: { a: 3 } } }), t)).toBe("Vary the lengths");
  });

  it("keeps a key once, newest last, and at most the backend's limit", () => {
    expect(keptWith(project(["fight:a", "text:b"]), "fight:a")).toEqual(["text:b", "fight:a"]);
    const many = Array.from({ length: MAX_CHECKS_KEPT }, (_v, i) => `long:s${i}`);
    const kept = keptWith(project(many), "text:z");
    expect(kept).toHaveLength(MAX_CHECKS_KEPT);
    expect(kept[kept.length - 1]).toBe("text:z");
    expect(kept[0]).toBe("long:s1");
  });

  it("groups the notes by the shot they sit on", () => {
    const by = notesByShot([note({ code: "fight", at: "a" }), note({ code: "text", at: "a" }), note({ code: "long", at: "c" })]);
    expect(by.get("a")?.map((n) => n.code)).toEqual(["fight", "text"]);
    expect(by.get("b")).toBeUndefined();
  });
});

describe("ShotChecks", () => {
  const story = { busy: false, op: vi.fn(async () => true) } as unknown as UseStoryboardResult;

  it("shows each note with its fix and Keep as is, and the writer's fix off with no writer", () => {
    const html = renderToStaticMarkup(
      <ShotChecks story={story} project={project()} writing={false} onRewrite={() => undefined}
        writerOff="No chat model is loaded."
        notes={[
          note({ code: "fight", at: "a", words: ["fight"], fix: { kind: "rewrite", shotId: "a", ask: "x" } }),
          note({ code: "long", at: "a", seconds: 9, limit: 5, fix: { kind: "lengths", seconds: { a: 5 } } }),
        ]} />,
    );
    expect(html).toContain('data-check="fight"');
    expect(html).toContain("Rewrite with the writer");
    expect(html).toContain("Shorten to 5 s");
    expect(html.match(/Keep as is/g)).toHaveLength(2);
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*title="No chat model is loaded\."/);
    expect(html).toContain("<svg");
  });

  it("shows nothing without notes", () => {
    expect(renderToStaticMarkup(<ShotChecks story={story} project={project()} notes={[]} writing={false}
      onRewrite={() => undefined} writerOff={null} />)).toBe("");
  });
});
