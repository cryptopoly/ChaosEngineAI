/**
 * Many models write maths as \( x \) and \[ x \]; the Markdown reader knows dollar signs only, and it takes the
 * backslashes away. This turns the brackets into double dollar signs, which also hold a single dollar sign. Code and
 * addresses are left as they are, and so are brackets that were only escaped, as in \[a note\].
 */
const FENCED_CODE = /^[ \t>]*(?<fence>`{3,}(?!`)|~{3,}(?!~))[^\n]*\n[\s\S]*?(?:^[ \t>]*\k<fence>[`~]*[ \t]*$|$(?![\s\S]))/.source;
const CODE_SPAN = /(?<ticks>`+)(?!`)(?:(?!\n[ \t]*\n)[\s\S])*?[^`]\k<ticks>(?!`)/.source;
/** Ticks that nothing closes, all at once: tried again from each of them, a long row of them held up the page. */
const TICKS = /`+/.source;
const ESCAPED_BACKSLASH = /\\\\/.source;
/** Where a link leads to, which may have brackets of its own, as in [Bath](https://example.com/Bath_\(UK\)). */
const LINKED = /\]\((?:\\.|\((?:\\.|[^()\s\\])*\)|[^()\s\\])*/.source;
const ADDRESS = /(?:https?:\/\/|www\.)[^\s<\]]+/.source;
const INLINE = /\\\(([\s\S]+?)\\\)/.source;
/** With the full stop that ends the sentence: it belongs behind the formula, not on a line below it. */
const DISPLAY = /\\\[([\s\S]+?)\\\](?:([.,;])(?=[ \t]*$))?/.source;
const PARTS = new RegExp([FENCED_CODE, CODE_SPAN, TICKS, ESCAPED_BACKSLASH, LINKED, ADDRESS, INLINE, DISPLAY].join("|"), "gm");

const MATHS_SIGN = /[\\^_=]/;
const WORD = /\p{L}{4}/u;

export function dollarMaths(text: string): string {
  if (!text.includes("\\(") && !text.includes("\\[")) return text;
  return text.replace(PARTS, (whole, _fence, _ticks, inline?: string, display?: string, stop?: string, at = 0) => {
    if (inline !== undefined) {
      const words = WORD.test(inline) && !MATHS_SIGN.test(inline);
      return words || !inline.trim() ? whole : `$$${inline.trim()}$$`;
    }
    if (display === undefined) return whole;
    const before = text.slice(0, at).split("\n").pop() ?? "";
    const after = text.slice(at + whole.length).split("\n", 1)[0];
    // The lines of a formula in a quote or a list item begin as that one does, or they would end it.
    const margin = (/^(?:[ \t>]|[-*+] |\d+[.)] )*/.exec(before) ?? [""])[0];
    const alone = before === margin && !after.trim();
    if (!MATHS_SIGN.test(display) && (WORD.test(display) || !alone)) return whole;
    if (/^[ \t>]*\|/.test(before)) return `$$${display.trim()}$$${stop ?? ""}`; // a row of a table is one line
    const next = `\n${margin.replace(/[^ \t>]/g, " ")}`;
    const formula = display.replace(/^[ \t]*\n[ \t>]*/, "").replace(/\n[ \t>]*$/, "").trim();
    return `${before === margin ? "" : next}$$${next}${formula}${stop ?? ""}${next}$$${after.trim() ? next : ""}`;
  });
}
