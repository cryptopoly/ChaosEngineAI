import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { SliderField } from "../SliderField";

describe("SliderField", () => {
  it("tells a screen reader its name and the value as shown (SC-12)", () => {
    const markup = renderToStaticMarkup(
      <SliderField label="Context" value={32768} min={256} max={131072} step={256} formatValue={(v) => `${v / 1024}K tokens`} onChange={() => undefined} />,
    );
    const input = markup.match(/<input[^>]*>/)![0];
    expect(input).toContain('aria-label="Context"');
    expect(input).toContain('aria-valuetext="32K tokens"');
  });
});
