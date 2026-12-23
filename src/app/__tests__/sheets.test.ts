import { describe, expect, it } from "vitest";
import sheets from "../sheets.ts?raw";

const named = [...sheets.matchAll(/^import "(.+)";$/gm)].map(([, path]) => path.replace(/^\.\.\//, "/src/").replace(/^\.\//, "/src/app/"));
/** main.tsx adds these two after all the others. */
const LAST = ["/src/styles.css", "/src/app/phone.css"];

describe("the list of style sheets", () => {
  it("names every sheet once: one that came with a tab's file would win over styles.css", () => {
    // The pieces in src/styles come in through styles.css (stylesheetBraces.test.ts checks its list).
    const all = Object.keys(import.meta.glob(["/src/**/*.css", "!/src/styles/*.css"]));
    expect(all.length).toBeGreaterThan(50);
    expect([...named, ...LAST].sort()).toEqual(all.sort());
  });
});
