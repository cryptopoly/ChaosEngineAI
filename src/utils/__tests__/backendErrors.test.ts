import { afterEach, describe, expect, it, vi } from "vitest";
import { readErrorDetail } from "../../api";
import en from "../../locales/en/errors.json";
import { backendErrorText } from "../backendErrors";

vi.mock("i18next", () => ({
  default: {
    t: (key: string, values: Record<string, string> = {}) => {
      const text = key.replace("errors:", "").split(".").reduce<unknown>((at, part) => (at as Record<string, unknown>)?.[part], en);
      return typeof text === "string" ? `[${text}]`.replace(/\{(\w+)\}/g, (_, name: string) => values[name]) : "NO TEXT";
    },
  },
}));

afterEach(() => vi.unstubAllGlobals());

describe("What the backend could not do (MS-11, MS-18)", () => {
  it("has a sentence of the app's own for every key", () => {
    for (const key of ["diskFull", "unexpected", "modelDirectory.relative", "modelDirectory.file", "modelDirectory.listed", "modelDirectory.gone"]) {
      const text = backendErrorText({ key, name: "Mine" });
      expect(text, key).toMatch(/^\[.+\]$/);
      expect(text).not.toContain("{");
    }
    expect(backendErrorText({ key: "modelDirectory.listed", name: "Mine" })).toContain("as Mine");
    expect(backendErrorText({ key: "of a newer backend" })).toBeNull();
    expect(backendErrorText(undefined)).toBeNull();
  });

  it("is what a page reads from the answer", async () => {
    const answer = (detail: unknown) => new Response(JSON.stringify({ detail }), { status: 500 });
    expect(await readErrorDetail(answer({ message: "x", localized: "x", say: { key: "diskFull" } }), "f")).toContain("The disk is full");
    expect(await readErrorDetail(answer({ message: "x", localized: "its own", say: { key: "newer" } }), "f")).toBe("its own");
  });
});
