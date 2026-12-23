// eslint-disable-next-line @typescript-eslint/no-explicit-any
declare function require(id: string): any;
const { readFileSync } = require("node:fs") as { readFileSync: (p: URL, enc: string) => string };

/** A style sheet as text; the path starts at this folder. (Imported with `?raw`, vitest gives every sheet as "".) */
export function sheetText(path: string): string {
  return readFileSync(new URL(path, import.meta.url), "utf8");
}

/** `styles.css` as one text, for the tests that read its rules: each `@import` line replaced by the piece it names. */
export function stylesText(): string {
  return sheetText("../styles.css").replace(/^@import "\.(\/styles\/.+)";\n/gm, (_line, piece: string) => sheetText(`..${piece}`));
}
