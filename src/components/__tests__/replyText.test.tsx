import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, o: Record<string, string>) => o.defaultValue.replace(/\{(\w+)\}/g, (_all, name: string) => o[name]),
  }),
}));

import { dollarMaths } from "../replyMaths";
import { RichMarkdown } from "../RichMarkdown";

const html = (text: string) => renderToStaticMarkup(<RichMarkdown>{text}</RichMarkdown>);

describe("links in a reply (CHAT-03)", () => {
  it("open in the person's browser, never in the app's window", () => {
    for (const address of ["https://example.com/a?b=1", "http://example.com", "mailto:me@example.com"]) {
      expect(html(`[there](${address})`)).toContain(`<a href="${address}" target="_blank" rel="noopener noreferrer">there</a>`);
    }
    expect(html("see https://example.com/x now")).toContain('href="https://example.com/x" target="_blank"');
  });

  it("are plain text when no browser can open them: such a page would load in the app's window", () => {
    for (const address of ["notes.md", "/etc/passwd", "javascript:alert(1)", "//example.com/x", "irc://host/room"]) {
      const out = html(`[there](${address})`);
      expect(out).not.toContain("<a");
      expect(out).toContain("there");
    }
  });

  it("to a footnote stay in the reply", () => {
    const out = html("Text[^1]\n\n[^1]: The note");
    expect(out).toMatch(/<a href="#user-content-fn-1"[^>]*id="user-content-fnref-1"/);
    expect(out).not.toContain("_blank");
  });
});

describe("pictures in a reply (CHAT-10)", () => {
  it("from the web are named, not fetched", () => {
    for (const address of ["https://example.com/p.png?q=words", "http://127.0.0.1:9/none.png", "//example.com/p.png"]) {
      const out = html(`![A cat](${address})`);
      expect(out).not.toContain("<img");
      expect(out).toContain("A cat");
      expect(out).toContain("Load picture from ");
    }
    expect(html("![](https://user:pw@example.com:81/p.png)")).toContain("Load picture from example.com:81");
  });

  it("of the app itself are shown", () => {
    expect(html("![A cat](/pictures/cat.png)")).toContain('<img src="/pictures/cat.png" alt="A cat"/>');
  });
});

describe("maths in brackets (CHAT-13)", () => {
  const drawn = (text: string) => (html(text).match(/class="katex"/g) ?? []).length;
  const large = (text: string) => (html(text).match(/class="katex-display"/g) ?? []).length;

  it("is drawn in a sentence and on a line of its own", () => {
    expect(drawn("So \\( x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a} \\) and \\(a\\) hold.")).toBe(2);
    expect(large("So \\( x^2 \\) holds.")).toBe(0);
    expect(large("The formula:\n\\[ x = \\frac{1}{2} \\]\nand the rest.")).toBe(1);
    expect(large("The formula:\n\n\\[\nx = \\frac{1}{2}\n\\]\n\nand the rest.")).toBe(1);
    expect(large("This is \\[ x = 1 \\] so.")).toBe(1);
    expect(large("\\[ \\begin{matrix} a \\\\[4pt] b \\end{matrix} \\]")).toBe(1);
  });

  it("stays in the list item or the quote it stands in", () => {
    const list = html("1. First:\n   \\[ x = 1 \\]\n2. Second \\(y\\)");
    expect(list.match(/<ol/g)).toHaveLength(1);
    expect(list.match(/<li>/g)).toHaveLength(2);
    expect(list.indexOf("katex-display")).toBeLessThan(list.lastIndexOf("<li>"));
    expect(large("- \\[ x = 1 \\]\n- two")).toBe(1);
    const quote = html("> \\[\n> x = 1\n> \\]\n> said he");
    expect(quote.match(/<blockquote>/g)).toHaveLength(1);
    expect(quote).toContain("katex-display");
    expect(quote).not.toContain("&gt;");
  });

  it("keeps the full stop with the formula", () => {
    expect(dollarMaths("\\[ x = 1 \\].")).toBe("$$\nx = 1.\n$$");
  });

  it("is left alone in code", () => {
    for (const text of ["`\\(x\\)`", "``a ` \\(x\\)``", "```\n\\[ x = 1 \\]\n```", "```tex\n\\(x\\)", "~~~\n\\(x\\)\n~~~\nend"]) {
      expect(dollarMaths(text)).toBe(text);
    }
    expect(dollarMaths("`a` \\(x\\) `b`")).toBe("`a` $$x$$ `b`");
    expect(dollarMaths("a stray ` tick\n\nand \\(x\\) `b`")).toContain("$$x$$");
  });

  it("is not made of brackets that were only escaped", () => {
    for (const text of ["\\[Note\\] read this", "see \\[1\\] and \\[2\\]", "he left \\(for good\\)", "C:\\\\(x\\\\)"]) {
      expect(dollarMaths(text)).toBe(text);
    }
  });

  it("holds dollar signs and leaves the ones around it", () => {
    expect(drawn("It is \\( \\text{\\$5} \\) then.")).toBe(1);
    expect(drawn("Both $a$ and $$b$$ stay.")).toBe(2);
  });
});
