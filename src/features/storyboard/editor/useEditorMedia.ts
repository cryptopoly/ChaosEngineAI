/**
 * The Editor's file handling (D0224). `useAddFiles`: the desktop file dialog and the desktop's own drag and drop hand
 * over paths (nothing is copied twice); a browser hands over File objects, which are uploaded first. Either way the
 * files go in with one `add_media` op, so one Undo takes them all off; a file that cannot be read is left out and named
 * (SF-08). `usePreviewCopies`: asks which clips need a
 * light preview copy and keeps asking while copies are being made.
 */
import { isTauri } from "@tauri-apps/api/core";
import { useCallback, useEffect, useRef, useState } from "react";
import { checkStoryboardMedia, getStoryboardProxies, StoryboardApiError, uploadStoryboardMedia } from "../../../api";
import type { StoryboardProxy } from "../../../api/storyboard";
import type { StoryboardProject } from "../../../types";
import { formatBytes } from "../../../utils/format";
import type { UseStoryboardResult } from "../useStoryboard";
import { ALL_MEDIA_EXTENSIONS, copiesPending, shotClips, sortFiles } from "./editorLogic";

export const COPY_POLL_MS = 2000;

export interface AddFilesState {
  /** "Uploading 2 of 5" style progress while browser files are sent, else null. */
  uploading: { done: number; total: number } | null;
  adding: boolean;
  /** Names of files left out because the Editor does not take their type. */
  refused: string[];
  /** Names of files left out because they cannot be read: damaged, not what their name says, or too large (with the limit). */
  broken: string[];
  error: string | null;
}

const fileName = (path: string) => path.split(/[\\/]/).pop() ?? path;

export function useAddFiles(story: UseStoryboardResult, index: () => number | undefined) {
  const [state, setState] = useState<AddFilesState>({ uploading: null, adding: false, refused: [], broken: [], error: null });
  const storyRef = useRef(story);
  storyRef.current = story;

  const addPaths = useCallback(
    async (paths: string[], refused: string[] = [], names?: string[], broken: string[] = []) => {
      setState({ uploading: null, adding: paths.length > 0, refused, broken, error: null });
      if (!paths.length) return false;
      const at = index();
      // `add_media` takes all of its files or none, so the unreadable ones are left out first. Without an answer all go in.
      const { unreadable, tooLarge, maxBytes } = await checkStoryboardMedia(paths).catch(() => ({ unreadable: [], tooLarge: [], maxBytes: 0 }));
      const bad = new Set<number>(unreadable);
      const big = new Set<number>(tooLarge);
      const good = <T,>(items: T[]) => items.filter((_, i) => !bad.has(i));
      if (bad.size) setState((s) => ({ ...s, broken: [...broken, ...(names ?? paths.map(fileName)).map((name, i) => (big.has(i) ? `${name} (> ${formatBytes(maxBytes)})` : name)).filter((_, i) => bad.has(i))] }));
      const ok = bad.size < paths.length
        && await storyRef.current.op("add_media", { paths: good(paths), ...(at !== undefined ? { index: at } : {}), ...(names ? { names: good(names) } : {}) });
      setState((s) => ({ ...s, adding: false }));
      return ok;
    },
    [index],
  );

  /** Paths from the desktop (dialog or drop). */
  const addLocalPaths = useCallback(
    async (paths: string[]) => {
      const { usable, refused } = sortFiles(paths.map((path) => ({ name: path })));
      return await addPaths(usable.map((item) => item.name), refused.map((item) => fileName(item.name)));
    },
    [addPaths],
  );

  /** File objects from a browser drop or file input: uploaded one by one, then added together. */
  const addBrowserFiles = useCallback(
    async (files: File[]) => {
      const { usable, refused } = sortFiles(files);
      const sent: { handle: string; name: string }[] = [];
      const broken: string[] = [];
      setState({ uploading: { done: 0, total: usable.length }, adding: false, refused: refused.map((f) => f.name), broken, error: null });
      try {
        for (const file of usable) {
          try {
            sent.push({ handle: (await uploadStoryboardMedia(file)).handle, name: file.name });
          } catch (err) {
            // 400 is about this one file (its bytes are no picture, video or sound); any other answer stops the rest too.
            if (!(err instanceof StoryboardApiError) || err.status !== 400) throw err;
            broken.push(file.name);
          }
          setState((s) => ({ ...s, uploading: { done: sent.length + broken.length, total: usable.length } }));
        }
      } catch (err) {
        setState((s) => ({ ...s, uploading: null, error: err instanceof Error ? err.message : String(err) }));
        return false;
      }
      return await addPaths(sent.map((f) => f.handle), refused.map((f) => f.name), sent.map((f) => f.name), broken);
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

  const clear = useCallback(() => setState((s) => ({ ...s, refused: [], broken: [], error: null })), []);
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
