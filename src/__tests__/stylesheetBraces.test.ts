/**
 * Guards the stylesheets against a merge that leaves a rule open. A missing "}" does not fail the build: the
 * browser reads every later rule as nested inside the open one, so whole features (take compare, the sample
 * card) silently lose their layout.
 */
import { describe, expect, it } from "vitest";
import { sheetText } from "./stylesText";

/** The path of every stylesheet under src. */
const files = Object.keys(import.meta.glob("../**/*.css"));

/** The first line where a top-level rule starts while another rule is still open, or null. */
function firstUnclosed(source: string): number | null {
  const text = source.replace(/\/\*[\s\S]*?\*\//g, (comment) => comment.replace(/[^\n]/g, " "));
  let depth = 0;
  const lines = text.split("\n");
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    // A selector at column 0 opens a top-level rule; inside an at-rule block, rules are indented.
    if (depth > 0 && /^[.#a-zA-Z[:*@]/.test(line) && line.includes("{")) return i + 1;
    for (const ch of line) {
      if (ch === "{") depth += 1;
      else if (ch === "}") depth -= 1;
    }
  }
  return depth === 0 ? null : lines.length;
}

describe("stylesheets", () => {
  it("finds the stylesheets", () => {
    expect(files.some((f) => f.endsWith("styles.css"))).toBe(true);
  });
  it("finds a rule left open", () => {
    expect(firstUnclosed(".a {\n  color: red;\n\n.b {\n  color: blue;\n}\n")).toBe(4);
  });
  it("styles.css brings in every piece of src/styles once, in the order of its number", () => {
    const named = [...sheetText("../styles.css").matchAll(/^@import "\.\/(styles\/.+)";$/gm)].map((line) => `../${line[1]}`);
    expect(named).toEqual(files.filter((f) => f.startsWith("../styles/")).sort());
  });
  it.each(files)("%s closes every rule before the next top-level rule", (file) => {
    expect(firstUnclosed(sheetText(file))).toBeNull();
  });
});
