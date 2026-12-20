import { describe, expect, it } from "vitest";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
declare function require(id: string): any;
const { readFileSync } = require("node:fs") as { readFileSync: (p: URL, enc: string) => string };

describe("phone sizes (B1406)", () => {
  it("gives stand-alone text links a 32 px box at phone width", () => {
    const css = readFileSync(new URL("../phone.css", import.meta.url), "utf8");
    const rule = css.match(/:is\(\.link-button, \.mixer__link, \.video-tools-row__link\) \{([^}]*)\}/);
    expect(rule?.[1]).toContain("min-height: calc(32px / var(--ui-scale, 1))");
  });
});
