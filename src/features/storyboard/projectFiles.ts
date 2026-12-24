/**
 * Reveal or download a file of a project, and copy its path: shared by the Mixer (captions) and the Export tab.
 * In the desktop app the file is shown in its folder; in a browser it is downloaded.
 */
import { isTauri } from "@tauri-apps/api/core";
import { exportStoryboardBundle, fetchStoryboardFileBlobUrl, storyboardFilePath } from "../../api";
import { saveFile } from "../../utils/saveFile";
import { fileNameOf, projectFilePath } from "./mixer/mixerLogic";

/** Shows the file in its folder (desktop) or downloads it. Returns an error message, or null. */
export async function revealProjectFile(projectId: string, file: string, dataDirectory?: string): Promise<string | null> {
  const absolute = projectFilePath(dataDirectory, projectId, file);
  if (isTauri()) {
    try {
      const [{ revealItemInDir }, { homeDir }] = await Promise.all([import("@tauri-apps/plugin-opener"), import("@tauri-apps/api/path")]);
      const resolved = absolute.startsWith("~/") ? `${(await homeDir()).replace(/[\\/]+$/, "")}/${absolute.slice(2)}` : absolute;
      await revealItemInDir(resolved);
      return null;
    } catch {
      // fall through to the download
    }
  }
  try {
    saveFile(await fetchStoryboardFileBlobUrl(projectId, file), fileNameOf(file));
    return null;
  } catch (err) {
    return err instanceof Error ? err.message : String(err);
  }
}

/** Copies the file's path on this machine; when the clipboard refuses, returns the API path to show instead. */
export async function copyProjectFilePath(projectId: string, file: string, dataDirectory?: string): Promise<string | null> {
  try {
    await navigator.clipboard.writeText(projectFilePath(dataDirectory, projectId, file));
    return null;
  } catch {
    return storyboardFilePath(projectId, file);
  }
}

/** Downloads a project's .chaosfilm bundle. Returns the file name and size. */
export async function downloadProjectBundle(projectId: string): Promise<{ name: string; bytes: number }> {
  const result = await exportStoryboardBundle(projectId);
  const name = result.file.split("/").pop() ?? "project.chaosfilm";
  saveFile(await fetchStoryboardFileBlobUrl(projectId, result.file), name);
  return { name, bytes: result.bytes };
}
