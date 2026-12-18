/**
 * B1583: ask for the person's attention when a long job they started ends while the desktop app is in the
 * background: the Dock icon bounces once on macOS, the taskbar button flashes on Windows. Nothing in a browser or
 * when the window has focus. Never throws. This replaces the system banner the backend used to post on macOS, which
 * belonged to Script Editor and opened it when clicked.
 */
import { isTauri } from "@tauri-apps/api/core";

export async function askAttention(): Promise<boolean> {
  try {
    if (!isTauri() || (typeof document !== "undefined" && document.hasFocus())) return false;
    const { getCurrentWindow, UserAttentionType } = await import("@tauri-apps/api/window");
    await getCurrentWindow().requestUserAttention(UserAttentionType.Informational);
    return true;
  } catch {
    return false;
  }
}
