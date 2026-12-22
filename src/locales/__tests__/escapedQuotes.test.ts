/** A quote escaped twice in the JSON shows a backslash on screen: (\"cartoon llama eating straw\") (FE-14). */
import { expect, it } from "vitest";

const catalogues = import.meta.glob("../*/*.json", { eager: true, import: "default" }) as Record<string, unknown>;

function strings(node: unknown, path: string): Array<[string, string]> {
  if (typeof node === "string") return [[path, node]];
  if (node && typeof node === "object") return Object.entries(node).flatMap(([key, value]) => strings(value, `${path}.${key}`));
  return [];
}

it("no text in any language has a backslash before a quote", () => {
  const texts = Object.entries(catalogues).flatMap(([file, content]) => strings(content, file));
  expect(texts.length).toBeGreaterThan(10_000);
  expect(texts.filter(([, text]) => text.includes('\\"')).map(([key]) => key)).toEqual([]);
});
