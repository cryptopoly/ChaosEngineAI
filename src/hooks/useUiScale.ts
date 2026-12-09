import { useCallback, useLayoutEffect, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";

export type UiScale = 0.85 | 0.9 | 0.95 | 1 | 1.1 | 1.25;

/** The choices in Settings > Appearance. 110 % and 125 % make text readable on a shared screen or a projector. */
export const UI_SCALES: UiScale[] = [0.85, 0.9, 0.95, 1, 1.1, 1.25];

const STORAGE_KEY = "chaosengine.uiScale.v1";
const DEFAULT_UI_SCALE: UiScale = 0.9;
const VALID_UI_SCALES = new Set<number>(UI_SCALES);

/**
 * How the UI scale reaches the page.
 *
 * - `native`: the desktop app zooms its webview (the same page zoom a browser's own zoom uses). The window then has
 *   fewer, larger CSS pixels, so `vw` / `vh`, media queries, fixed overlays and pointer maths all see the real
 *   space and the layout re-flows to it.
 * - `css`: a plain browser tab, where a page cannot zoom itself, scales the app shell with CSS `zoom` instead
 *   (sized with percentages, which every engine resolves the same way under `zoom`; viewport units do not:
 *   WebKitGTK 2.52 left a `100vw / scale` shell 1 / scale too large and clipped every page).
 *
 * `styles.css` reads the mode from `data-ui-zoom` on the root element.
 */
export type UiZoomMode = "native" | "css";

export function parseUiScale(raw: string | null): UiScale {
  const value = raw ? Number(raw) : DEFAULT_UI_SCALE;
  return VALID_UI_SCALES.has(value) ? value as UiScale : DEFAULT_UI_SCALE;
}

function readStoredScale(): UiScale {
  if (typeof window === "undefined") return DEFAULT_UI_SCALE;
  try {
    return parseUiScale(window.localStorage.getItem(STORAGE_KEY));
  } catch {
    return DEFAULT_UI_SCALE;
  }
}

function writeStoredScale(scale: UiScale) {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(STORAGE_KEY, String(scale));
  } catch {
    /* ignore quota / privacy mode errors */
  }
}

type SetWebviewZoom = (scale: number) => Promise<void>;

async function tauriSetZoom(scale: number): Promise<void> {
  const { getCurrentWebview } = await import("@tauri-apps/api/webview");
  await getCurrentWebview().setZoom(scale);
}

/**
 * Mark the root element with the zoom mode and the scale its CSS should compensate for.
 *
 * `--ui-scale` on the root is the zoom that applies to everything outside the shell (dialogs and menus rendered
 * into `body`): the scale itself under native zoom, 1 under CSS zoom, which only scales the shell. The shell sets
 * its own `--ui-scale` (App.tsx), so sizes divided by it stay the same on screen in both modes.
 */
export function markUiZoom(root: HTMLElement, mode: UiZoomMode, scale: number): void {
  root.dataset.uiZoom = mode;
  root.style.setProperty("--ui-scale", String(mode === "native" ? scale : 1));
}

/**
 * Apply a UI scale to the page. In the desktop app the webview zooms; if that is refused (an older shell without
 * the zoom permission) the page falls back to CSS zoom, so the setting still works.
 */
export async function applyUiScale(
  scale: number,
  {
    root = document.documentElement,
    native = isTauri(),
    setZoom = tauriSetZoom,
  }: { root?: HTMLElement; native?: boolean; setZoom?: SetWebviewZoom } = {},
): Promise<UiZoomMode> {
  if (!native) {
    markUiZoom(root, "css", scale);
    return "css";
  }
  try {
    await setZoom(scale);
    markUiZoom(root, "native", scale);
    return "native";
  } catch {
    markUiZoom(root, "css", scale);
    return "css";
  }
}

export function useUiScale() {
  const [uiScale, setUiScaleState] = useState<UiScale>(readStoredScale);

  // Persist inline on change so the read-then-write-back-identical-value
  // round-trip on mount is skipped entirely.
  const setUiScale = useCallback((scale: UiScale) => {
    setUiScaleState(scale);
    writeStoredScale(scale);
  }, []);

  useLayoutEffect(() => {
    void applyUiScale(uiScale);
  }, [uiScale]);

  return { uiScale, setUiScale };
}
