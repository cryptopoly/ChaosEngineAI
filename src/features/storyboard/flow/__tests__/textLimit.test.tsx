import type { ClipboardEvent, ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { charactersLost, useTextLimit } from "../useTextLimit";

/** The notice for `text`, after a paste of `pasted` into it when one is given. */
function notice(text: string, max: number, pasted?: string): string {
  let done = false;
  function Field() {
    const limit = useTextLimit(text, max);
    if (pasted !== undefined && !done) {
      done = true;
      const el = { value: text, selectionStart: text.length, selectionEnd: text.length };
      limit.field.onPaste({ currentTarget: el, clipboardData: { getData: () => pasted } } as unknown as ClipboardEvent<HTMLTextAreaElement>);
    }
    return limit.notice as ReactElement;
  }
  return renderToStaticMarkup(<Field />);
}

describe("a text near its limit (SF-15)", () => {
  it("counts what a paste loses, with what it replaces and with Windows line ends", () => {
    expect(charactersLost({ value: "12345", selectionStart: 5, selectionEnd: 5 }, "678", 10)).toBe(0);
    expect(charactersLost({ value: "12345", selectionStart: 5, selectionEnd: 5 }, "6789012", 10)).toBe(2);
    expect(charactersLost({ value: "12345", selectionStart: 0, selectionEnd: 5 }, "6789012", 10)).toBe(0);
    expect(charactersLost({ value: "", selectionStart: 0, selectionEnd: 0 }, "a\r\nb", 3)).toBe(0);
  });

  it("is silent far from the limit, counts near it, and says what a cut paste lost", () => {
    expect(notice("x".repeat(80), 100)).toMatch(/class="sr-only"><\/span>/);
    expect(notice("x".repeat(90), 100)).toContain(">90 of 100 characters<");
    expect(notice("x".repeat(4000), 4000, "y".repeat(1200))).toContain("the last 1,200 characters were left out. 4,000 fit here.");
    expect(notice("x".repeat(100), 100, "y")).toContain("the last character was left out.");
  });
});
