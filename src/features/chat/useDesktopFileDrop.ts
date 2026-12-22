/**
 * Files dropped on the desktop window while the chat is on screen (SC-4). The window takes the drop itself and hands
 * the page paths, which a page cannot open: the shell reads the files the person just dropped, each once, and refuses
 * any other path (`dropped_files.rs`). Pages are mounted one at a time and this listens only while the composer is,
 * so the Studio editor, which listens to the same event, never shares a drop with the chat.
 */
import { invoke, isTauri } from "@tauri-apps/api/core";
import { useEffect, useRef } from "react";
import { fileExtension, PICTURE_TYPE_BY_EXTENSION, refusalFor, type RefusalReason, type RefusedFile } from "./chatAttachments";

/** The shell's refusals; anything else (deleted, changed, already read) is "unreadable". */
const SHELL_REASONS: Record<string, RefusalReason> = { notAFile: "unsupported", unsupported: "unsupported", tooLarge: "tooLarge" };

/** Reads the dropped paths through the shell, leaving out what the chat cannot take. */
export async function readDroppedFiles(paths: string[], picturesAllowed: boolean): Promise<{ files: File[]; refused: RefusedFile[] }> {
  const files: File[] = [];
  const refused: RefusedFile[] = [];
  for (const path of paths) {
    const name = path.split(/[\\/]/).pop() || path;
    const type = PICTURE_TYPE_BY_EXTENSION[fileExtension(name)] ?? "";
    let reason = refusalFor({ name, type, size: 0 }, picturesAllowed);
    if (!reason) {
      try {
        const bytes = await invoke<ArrayBuffer | number[]>("read_dropped_file", { path });
        files.push(new File([new Uint8Array(bytes)], name, { type }));
      } catch (error) {
        reason = SHELL_REASONS[String(error)] ?? "unreadable";
      }
    }
    if (reason) refused.push({ name, reason });
  }
  return { files, refused };
}

export interface DesktopFileDropOptions {
  /** False while the person sees something else, such as an open dialog. */
  onScreen: () => boolean;
  picturesAllowed: boolean;
  /** A file is held over the window. */
  onOver: (over: boolean) => void;
  onFiles: (files: File[], refused: RefusedFile[]) => void;
}

export function useDesktopFileDrop(options: DesktopFileDropOptions): void {
  const latest = useRef(options);
  latest.current = options;
  useEffect(() => {
    if (!isTauri()) return undefined;
    let unlisten: (() => void) | null = null;
    let gone = false;
    void import("@tauri-apps/api/webview")
      .then(({ getCurrentWebview }) =>
        getCurrentWebview().onDragDropEvent(({ payload }) => {
          if (gone) return;
          const { onScreen, picturesAllowed, onOver } = latest.current;
          onOver((payload.type === "enter" || payload.type === "over") && onScreen());
          if (payload.type !== "drop" || payload.paths.length === 0 || !onScreen()) return;
          void readDroppedFiles(payload.paths, picturesAllowed).then(({ files, refused }) => {
            if (!gone) latest.current.onFiles(files, refused);
          });
        }),
      )
      .then((stop) => {
        if (gone) stop();
        else unlisten = stop;
      })
      .catch(() => undefined);
    return () => {
      gone = true;
      latest.current.onOver(false);
      unlisten?.();
    };
  }, []);
}
