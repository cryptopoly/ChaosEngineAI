/**
 * The Music Library list: load, rename, tag and delete. The list is loaded whole (newest first) and the
 * Library screen filters and sorts it in the browser (`filterLibrary`), so typing in the search box never
 * waits for the backend.
 */
import { useCallback, useRef, useState } from "react";
import { deleteMusicLibraryItems, getMusicLibrary, updateMusicLibraryItem } from "../api";
import type { MusicLibraryItem } from "../types";
import { errorText } from "../utils/errorText";
import { useOwnError } from "./useOwnError";

export function useMusicLibrary(setErrorProp: (message: string | null, only?: string) => void) {
  const errorRef = useRef(setErrorProp);
  errorRef.current = setErrorProp;
  const setError = useCallback((text: string | null) => errorRef.current(text), []);
  const tellReadError = useOwnError(setErrorProp);
  const [items, setItems] = useState<MusicLibraryItem[]>([]);
  const [diskBytes, setDiskBytes] = useState(0);
  const [loaded, setLoaded] = useState(false);

  const refreshLibrary = useCallback(async () => {
    try {
      const result = await getMusicLibrary();
      setItems(result.items);
      setDiskBytes(result.diskBytes);
      setLoaded(true);
      tellReadError(null);
    } catch (err) {
      tellReadError(errorText(err));
    }
  }, [tellReadError]);

  // No fetch on mount: the Library screen reads the list when it opens, and a run or a delete refreshes it.

  const patchItem = useCallback(
    async (id: string, patch: { title?: string; tags?: string[] }) => {
      setError(null);
      try {
        const next = await updateMusicLibraryItem(id, patch);
        setItems((previous) => previous.map((item) => (item.id === id ? next : item)));
        return next;
      } catch (err) {
        setError(errorText(err));
        return null;
      }
    },
    [setError],
  );

  const deleteItems = useCallback(
    async (ids: string[]) => {
      setError(null);
      try {
        const deleted = await deleteMusicLibraryItems(ids);
        setItems((previous) => previous.filter((item) => !deleted.includes(item.id)));
        await refreshLibrary();
        return deleted;
      } catch (err) {
        setError(errorText(err));
        return [];
      }
    },
    [setError, refreshLibrary],
  );

  return { items, diskBytes, loaded, refreshLibrary, renameItem: (id: string, title: string) => patchItem(id, { title }), setTags: (id: string, tags: string[]) => patchItem(id, { tags }), deleteItems };
}
