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

/** The section asked for before Settings mounted, once. */
export function takeRequestedSettingsSection(): SettingsSectionId | null {
  const id = pending;
  pending = null;
  return id;
}

export function onSettingsSectionRequest(listener: (id: SettingsSectionId) => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
