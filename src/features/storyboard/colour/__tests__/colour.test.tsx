/** The Colour group on the Export step (B1490): defaults, the patches it sends and its closed summary. */
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import type { StoryboardProject } from "../../../../types";
import { ColourPanel } from "../ColourPanel";
import { COLOUR_DEFAULTS, colourChanged, colourDefaults, colourOf, colourPatch, shotChoice, shotChoicePatch, shotName } from "../colourLogic";

const project = (colour?: Partial<StoryboardProject["export"]["colour"]>) =>
  ({
    id: "p1",
    revision: 3,
    shots: [{ id: "a", title: "Harbour" }, { id: "b", title: "" }],
    export: colour ? { colour: { ...COLOUR_DEFAULTS, ...colour } } : {},
  }) as unknown as StoryboardProject;

describe("colour settings", () => {
  it("an old project gets the defaults: medium match, no look, fine grain", () => {
    expect(colourOf(project())).toEqual(COLOUR_DEFAULTS);
    expect(colourChanged(colourOf(project()))).toBe(0);
    expect(colourChanged(colourOf(project({ look: "warm", shotsOff: ["a"] })))).toBe(2);
  });

  it("the clip editor's own start, matching off, does not count as a change (D0246)", () => {
    const mine = { ...project({ match: "off" }), editor: true } as StoryboardProject;
    expect(colourChanged(colourOf(mine), colourDefaults(mine))).toBe(0);
    expect(colourChanged(colourOf(project({ match: "off" })), colourDefaults(project()))).toBe(1);
  });

  it("a shot's reference choice: automatic, another shot or off, never both", () => {
    const base = colourOf(project({ shotRefs: { b: "a" } }));
    expect(shotChoice(base, "b")).toBe("a");
    expect(shotChoice(base, "a")).toBe("auto");
    const off = shotChoicePatch(base, "b", "off").export.colour;
    expect(off).toEqual({ shotRefs: {}, shotsOff: ["b"] });
    const back = shotChoicePatch({ ...base, ...off }, "b", "auto").export.colour;
    expect(back).toEqual({ shotRefs: {}, shotsOff: [] });
    expect(colourPatch({ look: "film" })).toEqual({ export: { colour: { look: "film" } } });
  });

  it("names a shot by its place and title", () => {
    const word = (n: number) => `Shot ${n}`;
    expect(shotName(project(), "a", word)).toBe("Shot 1 · Harbour");
    expect(shotName(project(), "b", word)).toBe("Shot 2");
  });
});

describe("ColourPanel", () => {
  it("shows what is on in its closed summary", () => {
    const html = renderToStaticMarkup(<ColourPanel project={project({ look: "warm" })} disabled={false} onChange={() => undefined} />);
    expect(html).toContain("Colour");
    expect(html).toContain("Match: Medium");
    expect(html).toContain("Grade: Warm");
    expect(html).toContain("Grain: Fine");
  });

  it("says when matching is off", () => {
    const html = renderToStaticMarkup(<ColourPanel project={project({ match: "off", grain: "off" })} disabled={false} onChange={() => undefined} />);
    expect(html).toContain("No matching");
    expect(html).not.toContain("Grain:");
  });
});
