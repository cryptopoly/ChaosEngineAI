import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

const seen = vi.hoisted(() => ({ props: [] as Array<Record<string, unknown>> }));
vi.mock("react-markdown", () => ({
  default: (props: Record<string, unknown> & { children: string }) => {
    seen.props.push(props);
    return <p>{props.children}</p>;
  },
}));

import { RichMarkdown } from "../RichMarkdown";

describe("RichMarkdown", () => {
  it("is memoised, so a message whose text did not change is not parsed again", () => {
    // The thread renders again on every streamed token and every workspace poll.
    expect((RichMarkdown as unknown as { $$typeof: symbol }).$$typeof).toBe(Symbol.for("react.memo"));
    // No custom comparison: the text is the only prop, compared by value.
    expect((RichMarkdown as unknown as { compare: unknown }).compare).toBeNull();
  });

  it("hands react-markdown the same plugin lists and renderers on every render", () => {
    seen.props = [];
    expect(renderToStaticMarkup(<RichMarkdown>one</RichMarkdown>)).toBe("<p>one</p>");
    renderToStaticMarkup(<RichMarkdown>two</RichMarkdown>);
    const [first, second] = seen.props;
    expect(second.remarkPlugins).toBe(first.remarkPlugins);
    expect(second.rehypePlugins).toBe(first.rehypePlugins);
    expect(second.components).toBe(first.components);
  });
});
