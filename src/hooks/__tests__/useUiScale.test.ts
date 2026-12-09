import { describe, expect, it, vi } from "vitest";
import { UI_SCALES, applyUiScale, markUiZoom, parseUiScale } from "../useUiScale";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
declare function require(id: string): any;
const { readFileSync } = require("node:fs") as { readFileSync: (p: URL, enc: string) => string };

function fakeRoot() {
  const props = new Map<string, string>();
  const root = {
    dataset: {} as Record<string, string>,
    style: { setProperty: (name: string, value: string) => props.set(name, value) },
  };
  return { root: root as unknown as HTMLElement, props, dataset: root.dataset };
}

describe("UI scale", () => {
  it("offers sizes above 100 % for a shared screen", () => {
    expect(UI_SCALES).toContain(1.1);
    expect(UI_SCALES).toContain(1.25);
  });

  it("keeps a stored large size and falls back to 90 % for anything unknown", () => {
    expect(parseUiScale("1.25")).toBe(1.25);
    expect(parseUiScale("1.1")).toBe(1.1);
    expect(parseUiScale("2")).toBe(0.9);
    expect(parseUiScale(null)).toBe(0.9);
  });

  it("zooms the desktop webview and tells the CSS the page is zoomed as a whole", async () => {
    const { root, props, dataset } = fakeRoot();
    const setZoom = vi.fn(async () => undefined);
    expect(await applyUiScale(0.9, { root, native: true, setZoom })).toBe("native");
    expect(setZoom).toHaveBeenCalledWith(0.9);
    expect(dataset.uiZoom).toBe("native");
    expect(props.get("--ui-scale")).toBe("0.9");
  });

  it("falls back to CSS zoom in a browser tab or when the webview refuses to zoom", async () => {
    const browser = fakeRoot();
    const setZoom = vi.fn(async () => undefined);
    expect(await applyUiScale(1.25, { root: browser.root, native: false, setZoom })).toBe("css");
    expect(setZoom).not.toHaveBeenCalled();
    expect(browser.dataset.uiZoom).toBe("css");
    // Only the shell is zoomed, so what sits outside it (dialogs in body) compensates for nothing.
    expect(browser.props.get("--ui-scale")).toBe("1");

    const refused = fakeRoot();
    const failing = vi.fn(async () => { throw new Error("not allowed"); });
    expect(await applyUiScale(0.85, { root: refused.root, native: true, setZoom: failing })).toBe("css");
    expect(refused.dataset.uiZoom).toBe("css");
  });

  it("marks the root for either mode", () => {
    const { root, props, dataset } = fakeRoot();
    markUiZoom(root, "native", 1.1);
    expect([dataset.uiZoom, props.get("--ui-scale")]).toEqual(["native", "1.1"]);
    markUiZoom(root, "css", 1.1);
    expect([dataset.uiZoom, props.get("--ui-scale")]).toEqual(["css", "1"]);
  });

  it("sizes the shell with percentages and zooms it with CSS only in css mode", () => {
    const css = readFileSync(new URL("../../styles.css", import.meta.url), "utf8");
    const shell = (css.match(/\n\.app-shell \{[^}]*\}/)?.[0] ?? "").replace(/\/\*[\s\S]*?\*\//g, "");
    expect(shell).toContain("width: 100%");
    expect(shell).toContain("height: 100%");
    expect(shell).not.toMatch(/zoom:|100v[wh]/);
    // Viewport units divided by the scale resolve differently under `zoom` across engines (WebKitGTK 2.52 clipped
    // every page): none may come back.
    expect(css).not.toMatch(/100v[wh]\s*\/\s*var\(--ui-scale/);
    expect(css).toMatch(/:root\[data-ui-zoom="css"\] \.app-shell \{\s*zoom: var\(--ui-scale\);/);
  });
});
