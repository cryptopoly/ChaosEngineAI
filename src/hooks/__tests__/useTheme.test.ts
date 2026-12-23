import { beforeEach, describe, expect, it, vi } from "vitest";

const { updateSettings } = vi.hoisted(() => ({ updateSettings: vi.fn(async (_payload: unknown) => ({})) }));
vi.mock("../../api", () => ({ updateSettings }));

import {
  THEME_BACKGROUND,
  THEME_CHOICES,
  THEME_STORAGE_KEY,
  applyTheme,
  chooseTheme,
  parseTheme,
  resetThemeForTests,
  resolveTheme,
} from "../useTheme";
import { stylesText } from "../../__tests__/stylesText";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
declare function require(id: string): any;
const { readFileSync } = require("node:fs") as { readFileSync: (p: URL, enc: string) => string };

function fakeRoot() {
  const root = { dataset: {} as Record<string, string> };
  return { root: root as unknown as HTMLElement, dataset: root.dataset };
}

/** A page with a root element, localStorage and a system light/dark setting. */
function fakePage(stored: string | null, systemLight = false) {
  const store = new Map<string, string>();
  if (stored !== null) store.set(THEME_STORAGE_KEY, stored);
  const documentElement = { dataset: {} as Record<string, string> };
  vi.stubGlobal("document", { documentElement });
  vi.stubGlobal("window", {
    localStorage: {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => void store.set(key, value),
    },
    matchMedia: () => ({ matches: systemLight, addEventListener: () => {}, removeEventListener: () => {} }),
  });
  resetThemeForTests();
  return { store, dataset: documentElement.dataset };
}

describe("theme choice", () => {
  it("offers System, Dark and Light", () => {
    expect(THEME_CHOICES).toEqual(["system", "dark", "light"]);
  });

  it("reads Dark for an install that never chose, and for anything unknown", () => {
    expect(parseTheme(null)).toBe("dark");
    expect(parseTheme(undefined)).toBe("dark");
    expect(parseTheme("sepia")).toBe("dark");
    expect(parseTheme("light")).toBe("light");
    expect(parseTheme("system")).toBe("system");
  });

  it("System follows the computer; Dark and Light do not", () => {
    expect(resolveTheme("system", true)).toBe("light");
    expect(resolveTheme("system", false)).toBe("dark");
    expect(resolveTheme("dark", true)).toBe("dark");
    expect(resolveTheme("light", false)).toBe("light");
  });
});

describe("applying the theme", () => {
  it("marks the root element with the resolved theme", () => {
    const light = fakeRoot();
    expect(applyTheme("light", { root: light.root, systemPrefersLight: false, native: false })).toBe("light");
    expect(light.dataset.theme).toBe("light");
    const system = fakeRoot();
    expect(applyTheme("system", { root: system.root, systemPrefersLight: true, native: false })).toBe("light");
    expect(system.dataset.theme).toBe("light");
    const dark = fakeRoot();
    expect(applyTheme("dark", { root: dark.root, systemPrefersLight: true, native: false })).toBe("dark");
    expect(dark.dataset.theme).toBe("dark");
  });

  it("tells the desktop window, and still themes the page when the window refuses", () => {
    const { root, dataset } = fakeRoot();
    const setWindowTheme = vi.fn(async () => undefined);
    applyTheme("light", { root, systemPrefersLight: false, native: true, setWindowTheme });
    expect(setWindowTheme).toHaveBeenCalledWith("light", "light");
    const refused = vi.fn(async () => {
      throw new Error("not allowed");
    });
    expect(applyTheme("dark", { root, systemPrefersLight: false, native: true, setWindowTheme: refused })).toBe("dark");
    expect(dataset.theme).toBe("dark");
  });

  it("leaves the window alone in a browser tab", () => {
    const { root } = fakeRoot();
    const setWindowTheme = vi.fn(async () => undefined);
    applyTheme("light", { root, systemPrefersLight: false, native: false, setWindowTheme });
    expect(setWindowTheme).not.toHaveBeenCalled();
  });
});

describe("choosing a theme", () => {
  beforeEach(() => {
    updateSettings.mockClear();
    vi.unstubAllGlobals();
  });

  it("changes the page at once, keeps the choice in this browser and saves it", () => {
    const page = fakePage(null);
    chooseTheme("light");
    expect(page.dataset.theme).toBe("light");
    expect(page.store.get(THEME_STORAGE_KEY)).toBe("light");
    expect(updateSettings).toHaveBeenCalledWith({ theme: "light" });
  });

  it("System takes the computer's setting", () => {
    const page = fakePage("light", false);
    chooseTheme("system");
    expect(page.dataset.theme).toBe("dark");
    expect(page.store.get(THEME_STORAGE_KEY)).toBe("system");
  });

  it("choosing the theme already shown saves it again without touching the page", () => {
    const page = fakePage("light");
    chooseTheme("light");
    expect(page.dataset.theme).toBeUndefined();
    expect(updateSettings).toHaveBeenCalledWith({ theme: "light" });
  });
});

describe("the theme before the first paint and in the style sheet", () => {
  const html = readFileSync(new URL("../../../index.html", import.meta.url), "utf8");
  const css = stylesText();
  const block = (start: string) => {
    const from = css.indexOf(start);
    return css.slice(from, css.indexOf("\n}\n", from));
  };
  const dark = block(":root {");
  const light = block(':root[data-theme="light"] {');
  const names = (text: string) => new Set([...text.matchAll(/^\s*(--[a-z0-9-]+):/gm)].map((match) => match[1]));
  const hex = (text: string, name: string) => new RegExp(`${name}:\\s*(#[0-9a-fA-F]{6})`).exec(text)?.[1] as string;
  const lum = (value: string) => {
    const c = [1, 3, 5].map((i) => parseInt(value.slice(i, i + 2), 16) / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  };
  const ratio = (a: string, b: string) => {
    const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x);
    return (hi + 0.05) / (lo + 0.05);
  };

  it("index.html sets data-theme from the same key before the style sheet loads", () => {
    expect(html).toContain(`"${THEME_STORAGE_KEY}"`);
    expect(html.indexOf("dataset.theme")).toBeGreaterThan(0);
    expect(html.indexOf("dataset.theme")).toBeLessThan(html.indexOf("/src/main.tsx"));
    expect(html).toContain(`background: ${THEME_BACKGROUND.light}`);
    expect(html).toContain(`background: ${THEME_BACKGROUND.dark}`);
  });

  it("the window background of each theme is that theme's --app-bg", () => {
    expect(hex(dark, "--app-bg")).toBe(THEME_BACKGROUND.dark);
    expect(hex(light, "--app-bg")).toBe(THEME_BACKGROUND.light);
  });

  it("the light theme gives a value to every colour token of the dark theme", () => {
    const layout = /^--(font-|app-padding|app-gap|panel-padding|panel-gap|radius-|ui-scale|lane-|accent-audio|accent-storyboard|on-media)/;
    const missing = [...names(dark)].filter((name) => !layout.test(name) && !names(light).has(name));
    expect(missing).toEqual([]);
    expect(light).toContain("color-scheme: light");
  });

  const SURFACES = ["--app-bg", "--surface", "--panel", "--panel-alt", "--sidebar-bg", "--selected-bg"];
  const TEXT = [
    "--text", "--muted", "--muted-strong", "--accent", "--accent-strong", "--success", "--warning", "--danger",
    "--red-1", "--red-2", "--amber-1", "--amber-3", "--orange-1", "--orange-2", "--green-1", "--green-3",
    "--blue-1", "--blue-2", "--purple-1", "--purple-2", "--code-comment", "--code-punct", "--ink-dim", "--ink-faint",
  ];

  it.each(TEXT)("light %s reaches 4.5:1 on every light surface", (name) => {
    for (const surface of SURFACES) {
      expect(ratio(hex(light, name), hex(light, surface)), `${name} on ${surface}`).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("light control borders keep 3:1 and text on the accent keeps 4.5:1", () => {
    for (const surface of ["--app-bg", "--surface", "--panel", "--panel-alt", "--sidebar-bg"]) {
      expect(ratio(hex(light, "--border-control"), hex(light, surface)), surface).toBeGreaterThanOrEqual(3);
    }
    expect(ratio(hex(light, "--on-accent"), hex(light, "--accent"))).toBeGreaterThanOrEqual(4.5);
    expect(ratio(hex(light, "--on-warning"), hex(light, "--warning"))).toBeGreaterThanOrEqual(4.5);
    expect(ratio(hex(light, "--on-accent"), hex(light, "--convert"))).toBeGreaterThanOrEqual(4.5);
  });

  it("the status colours stay apart from each other in light", () => {
    const status = ["--success", "--warning", "--danger", "--accent"].map((name) => hex(light, name));
    expect(new Set(status).size).toBe(4);
  });
});
