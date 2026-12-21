/**
 * Opens Settings at a given section from elsewhere in the app (the sidebar footer opens Diagnostics while the
 * backend is offline, SHELL-21). A request made before Settings mounts is taken when it mounts; one made while it
 * is open switches the section at once.
 */
export type SettingsSectionId = "general" | "storage" | "providers" | "integrations" | "skills" | "diagnostics" | "accelerators" | "disk";

const listeners = new Set<(id: SettingsSectionId) => void>();
let pending: SettingsSectionId | null = null;

export function requestSettingsSection(id: SettingsSectionId): void {
  if (listeners.size > 0) {
    listeners.forEach((listener) => listener(id));
    return;
  }
  pending = id;
}

/** The section asked for before Settings mounted. Read-only, so a double-run initializer sees it both times. */
export function requestedSettingsSection(): SettingsSectionId | null {
  return pending;
}

/** Settings is open: later requests go straight to it, and the one it opened at is used up. */
export function onSettingsSectionRequest(listener: (id: SettingsSectionId) => void): () => void {
  pending = null;
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
