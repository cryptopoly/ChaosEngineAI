/**
 * The Editor's file handling (D0224). `useAddFiles`: the desktop file dialog and the desktop's own drag and drop hand
 * over paths (nothing is copied twice); a browser hands over File objects, which are uploaded first. Either way the
 * files go in with one `add_media` op, so one Undo takes them all off. `usePreviewCopies`: asks which clips need a
 * light preview copy and keeps asking while copies are being made.
 */
import { isTauri } from "@tauri-apps/api/core";
import { useCallback, useEffect, useRef, useState } from "react";
import { getStoryboardProxies, uploadStoryboardMedia } from "../../../api";
import type { StoryboardProxy } from "../../../api/storyboard";
import type { StoryboardProject } from "../../../types";
import type { UseStoryboardResult } from "../useStoryboard";
import { ALL_MEDIA_EXTENSIONS, copiesPending, shotClips, sortFiles } from "./editorLogic";

export const COPY_POLL_MS = 2000;

export interface AddFilesState {
  /** "Uploading 2 of 5" style progress while browser files are sent, else null. */
  uploading: { done: number; total: number } | null;
  adding: boolean;
  /** Names of files left out because the Editor does not take their type. */
  refused: string[];
  error: string | null;
}

export function useAddFiles(story: UseStoryboardResult, index: () => number | undefined) {
  const [state, setState] = useState<AddFilesState>({ uploading: null, adding: false, refused: [], error: null });
  const storyRef = useRef(story);
  storyRef.current = story;

  const addPaths = useCallback(
    async (paths: string[], refused: string[] = [], names?: string[]) => {
      setState({ uploading: null, adding: paths.length > 0, refused, error: null });
      if (!paths.length) return false;
      const at = index();
      const ok = await storyRef.current.op("add_media", { paths, ...(at !== undefined ? { index: at } : {}), ...(names ? { names } : {}) });
      setState((s) => ({ ...s, adding: false }));
      return ok;
    },
    [index],
  );

  /** Paths from the desktop (dialog or drop). */
  const addLocalPaths = useCallback(
    async (paths: string[]) => {
      const { usable, refused } = sortFiles(paths.map((path) => ({ name: path })));
      return await addPaths(usable.map((item) => item.name), refused.map((item) => item.name.split(/[\\/]/).pop() ?? item.name));
    },
    [addPaths],
  );

  /** File objects from a browser drop or file input: uploaded one by one, then added together. */
  const addBrowserFiles = useCallback(
    async (files: File[]) => {
      const { usable, refused } = sortFiles(files);
      const handles: string[] = [];
      setState({ uploading: { done: 0, total: usable.length }, adding: false, refused: refused.map((f) => f.name), error: null });
      try {
        for (const file of usable) {
          handles.push((await uploadStoryboardMedia(file)).handle);
          setState((s) => ({ ...s, uploading: { done: handles.length, total: usable.length } }));
        }
      } catch (err) {
        setState((s) => ({ ...s, uploading: null, error: err instanceof Error ? err.message : String(err) }));
        return false;
      }
      return await addPaths(handles, refused.map((f) => f.name), usable.map((f) => f.name));
    },
    [addPaths],
  );

  /** The desktop file dialog (several files at once); false when there is no dialog here (a browser). */
  const pickWithDialog = useCallback(
    async (title: string): Promise<boolean> => {
      if (!isTauri()) return false;
      const { open } = await import("@tauri-apps/plugin-dialog");
      const picked = await open({ multiple: true, title, filters: [{ name: title, extensions: ALL_MEDIA_EXTENSIONS }] });
      const paths = Array.isArray(picked) ? picked : typeof picked === "string" ? [picked] : [];
      if (paths.length) await addLocalPaths(paths);
      return true;
    },
    [addLocalPaths],
  );

  // The desktop window delivers dropped files as paths through its own event, not the page's drop event.
  const [desktopDragOver, setDesktopDragOver] = useState(false);
  useEffect(() => {
    if (!isTauri()) return;
    let unlisten: (() => void) | null = null;
    let gone = false;
    void import("@tauri-apps/api/webview")
      .then(({ getCurrentWebview }) =>
        getCurrentWebview().onDragDropEvent((event) => {
          const payload = event.payload;
          if (payload.type === "over" || payload.type === "enter") setDesktopDragOver(true);
          else if (payload.type === "leave") setDesktopDragOver(false);
          else if (payload.type === "drop") {
            setDesktopDragOver(false);
            if (payload.paths.length) void addLocalPaths(payload.paths);
          }
        }),
      )
      .then((stop) => {
        if (gone) stop();
        else unlisten = stop;
      })
      .catch(() => undefined);
    return () => {
      gone = true;
      unlisten?.();
    };
  }, [addLocalPaths]);

  const clear = useCallback(() => setState((s) => ({ ...s, refused: [], error: null })), []);
  return { state, addBrowserFiles, pickWithDialog, desktopDragOver, clear };
}

/** Each shot clip's preview copy; null until the first answer. Polls while a copy is being made. */
export function usePreviewCopies(project: StoryboardProject, enabled: boolean): Record<string, StoryboardProxy> | null {
  const [copies, setCopies] = useState<Record<string, StoryboardProxy> | null>(null);
  const key = shotClips(project).join("\n");
  const projectId = project.id;
  useEffect(() => {
    if (!enabled) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const ask = async () => {
      try {
        const next = await getStoryboardProxies(projectId);
        if (stopped) return;
        setCopies(next);
        if (copiesPending(next)) timer = setTimeout(() => void ask(), COPY_POLL_MS);
      } catch {
        // No video tools yet, or the backend is busy: play the clips themselves.
        if (!stopped) setCopies({});
      }
    };
    void ask();
    return () => {
      stopped = true;
      if (timer) clearTimeout(timer);
    };
  }, [projectId, key, enabled]);
  return copies;
}
