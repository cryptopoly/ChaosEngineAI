import { isTauri } from "@tauri-apps/api/core";

/**
 * The one way the page saves a file: into the Downloads folder, and said on the page by name (SavedFileNotice). On the
 * desktop the shell tells how it went (window.rs); a browser tells nobody, so there it is only said that it began.
 */
export interface SavedFile {
  name: string;
  state: "started" | "saved" | "failed";
  /** Where the file is, once the shell has said so. */
  path: string | null;
}

let latest: SavedFile | null = null;
const followers = new Set<() => void>();
/** The files the shell has not told about yet: their names, by the address each was saved from. */
const going = new Map<string, string>();

function tell(next: SavedFile | null): void {
  latest = next;
  followers.forEach((follow) => follow());
}

export const savedFile = {
  get: (): SavedFile | null => latest,
  subscribe: (follow: () => void) => {
    followers.add(follow);
    return () => void followers.delete(follow);
  },
  dismiss: () => tell(null),
};

/** `file`: the file itself, or the blob address of one. */
export function saveFile(file: Blob | string, name: string): void {
  try {
    const url = typeof file === "string" ? file : URL.createObjectURL(file);
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    if (isTauri()) {
      going.set(url, name);
    } else {
      tell({ name, state: "started", path: null });
      setTimeout(() => URL.revokeObjectURL(url), 10_000);
    }
    document.body.appendChild(link);
    link.click();
    link.remove();
  } catch {
    tell({ name, state: "failed", path: null });
  }
}

/** The shell's word on a file: `file-saved` in window.rs. */
export function hearSaved({ url, path, success }: { url: string; path: string | null; success: boolean }): void {
  const name = going.get(url);
  if (name === undefined) return;
  going.delete(url);
  URL.revokeObjectURL(url);
  // A name that was taken gets a number, so the one on the disk is the one to say.
  const onDisk = path?.split(/[\\/]/).pop();
  tell({ name: onDisk || name, state: success ? "saved" : "failed", path: success ? path : null });
}
