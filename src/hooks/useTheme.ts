import { useEffect, useLayoutEffect, useSyncExternalStore } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { updateSettings } from "../api";

/**
 * The colour theme (Settings > General > Appearance, D0269): System, Dark or Light. Dark is the default, so an
 * existing install keeps its look.
 *
 * The choice is saved in the backend settings (`theme`), which the desktop shell also reads to colour its window
 * before the page loads. A copy in localStorage lets the script in index.html set `data-theme` on the root element
 * before the first paint, so the page never flashes the other theme. `styles.css` reads `data-theme`.
 */
export type ThemeChoice = "system" | "dark" | "light";
export type ResolvedTheme = "dark" | "light";

export const THEME_CHOICES: ThemeChoice[] = ["system", "dark", "light"];
export const THEME_STORAGE_KEY = "chaosengine.theme.v1";
const DEFAULT_THEME: ThemeChoice = "dark";
/** The app background of each theme: `--app-bg` in styles/01-tokens.css, index.html and `apply_window_theme` in src-tauri/src/lib.rs. */
export const THEME_BACKGROUND: Record<ResolvedTheme, string> = { dark: "#0f1215", light: "#f2f4f7" };

export function parseTheme(raw: unknown): ThemeChoice {
  return raw === "system" || raw === "dark" || raw === "light" ? raw : DEFAULT_THEME;
}

export function resolveTheme(choice: ThemeChoice, systemPrefersLight: boolean): ResolvedTheme {
  if (choice === "system") return systemPrefersLight ? "light" : "dark";
  return choice;
}

function lightQuery(): MediaQueryList | null {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return null;
  return window.matchMedia("(prefers-color-scheme: light)");
}

function readStoredTheme(): ThemeChoice {
  if (typeof window === "undefined") return DEFAULT_THEME;
  try {
    return parseTheme(window.localStorage.getItem(THEME_STORAGE_KEY));
  } catch {
    return DEFAULT_THEME;
  }
}

function writeStoredTheme(choice: ThemeChoice) {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, choice);
  } catch {
    /* ignore quota / privacy mode errors */
  }
}

let current: ThemeChoice = readStoredTheme();
/** The theme on the page now (System resolved): what index.html set before the first paint. */
let shown: ResolvedTheme =
  typeof document !== "undefined" && document.documentElement.dataset.theme === "light" ? "light" : "dark";
const listeners = new Set<() => void>();

type SetWindowTheme = (choice: ThemeChoice, resolved: ResolvedTheme) => Promise<void>;

/** The desktop window's title bar and the colour behind the page follow the theme. */
async function tauriSetWindowTheme(choice: ThemeChoice, resolved: ResolvedTheme): Promise<void> {
  const { getCurrentWindow } = await import("@tauri-apps/api/window");
  const appWindow = getCurrentWindow();
  // Dark leaves the title bar following the system, as it always did.
  await appWindow.setTheme(choice === "light" ? "light" : null);
  await appWindow.setBackgroundColor(THEME_BACKGROUND[resolved]);
}

/** Put a theme choice on the page: `data-theme` on the root element, and the desktop window's own colours. */
export function applyTheme(
  choice: ThemeChoice,
  {
    root = document.documentElement,
    systemPrefersLight = lightQuery()?.matches ?? false,
    native = isTauri(),
    setWindowTheme = tauriSetWindowTheme,
  }: { root?: HTMLElement; systemPrefersLight?: boolean; native?: boolean; setWindowTheme?: SetWindowTheme } = {},
): ResolvedTheme {
  const resolved = resolveTheme(choice, systemPrefersLight);
  root.dataset.theme = resolved;
  if (typeof document !== "undefined" && root === document.documentElement && resolved !== shown) {
    shown = resolved;
    listeners.forEach((listener) => listener());
  }
  // An older shell without the window permissions refuses; the page is themed all the same.
  if (native) void setWindowTheme(choice, resolved).catch(() => {});
  return resolved;
}


function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function setCurrent(choice: ThemeChoice) {
  if (choice === current) return;
  current = choice;
  writeStoredTheme(choice);
  applyTheme(choice);
  listeners.forEach((listener) => listener());
}

/** The user picks a theme: the page changes at once, then the choice is saved. */
export function chooseTheme(choice: ThemeChoice): void {
  setCurrent(choice);
  void updateSettings({ theme: choice }).catch(() => {});
}

/** The current choice and its setter, for the Appearance panel. */
export function useThemeChoice(): [ThemeChoice, (choice: ThemeChoice) => void] {
  const choice = useSyncExternalStore(subscribe, () => current, () => DEFAULT_THEME);
  return [choice, chooseTheme];
}

/** The theme on the page now, for the few components that pick a palette in code (the code block's syntax colours). */
export function useResolvedTheme(): ResolvedTheme {
  return useSyncExternalStore(subscribe, () => shown, () => "dark");
}

/**
 * App-level wiring: applies the theme, follows the system setting while the choice is System, and adopts the
 * saved setting when it arrives or changes (a fresh browser profile, or a change made from another window).
 */
export function useThemeSync(saved: ThemeChoice | undefined): void {
  const [choice] = useThemeChoice();

  // Only a change of the saved value is adopted, so a workspace poll that still carries the old value cannot undo
  // a choice whose save is in flight.
  useEffect(() => {
    if (saved !== undefined) setCurrent(parseTheme(saved));
  }, [saved]);

  useLayoutEffect(() => {
    applyTheme(choice);
    if (choice !== "system") return;
    const query = lightQuery();
    if (!query) return;
    const follow = () => applyTheme("system");
    query.addEventListener("change", follow);
    return () => query.removeEventListener("change", follow);
  }, [choice]);
}

/** Test seam: forget the choice held in memory and read localStorage again. */
export function resetThemeForTests(): void {
  current = readStoredTheme();
  shown = document.documentElement.dataset.theme === "light" ? "light" : "dark";
}
