/**
 * The Music Library list: load, rename, tag and delete. The list is loaded whole (newest first) and the
 * Library screen filters and sorts it in the browser (`filterLibrary`), so typing in the search box never
 * waits for the backend.
 */
import { useCallback, useRef, useState } from "react";
import { deleteMusicLibraryItems, deleteUnsavedMusicItem, getMusicLibrary, saveUnsavedMusicItem, updateMusicLibraryItem } from "../api";
import type { MusicLibraryItem, MusicUnsavedItem } from "../types";
import { errorText } from "../utils/errorText";

export function useMusicLibrary(setErrorProp: (message: string | null) => void) {
  const errorRef = useRef(setErrorProp);
  errorRef.current = setErrorProp;
  const setError = useCallback((text: string | null) => errorRef.current(text), []);
  const [items, setItems] = useState<MusicLibraryItem[]>([]);
  /** Finished tracks the library could not take; the backend keeps them. */
  const [unsaved, setUnsaved] = useState<MusicUnsavedItem[]>([]);
  const [diskBytes, setDiskBytes] = useState(0);
  const [loaded, setLoaded] = useState(false);

  const refreshLibrary = useCallback(async () => {
    try {
      const result = await getMusicLibrary();
      setItems(result.items);
      setUnsaved(result.unsaved ?? []);
      setDiskBytes(result.diskBytes);
      setLoaded(true);
    } catch (err) {
      setError(errorText(err));
    }
  }, [setError]);

  // No fetch on mount: the Library screen reads the list when it opens, the Studio when nothing has read it yet, and a run
  // or a delete refreshes it.

  const patchItem = useCallback(
    async (id: string, patch: { title?: string; tags?: string[] }) => {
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

  /** The saved item, or null when it still cannot be saved: the list then has the reason of this try. */
  const saveUnsaved = useCallback(
    async (id: string) => {
      const saved = await saveUnsavedMusicItem(id).catch(() => null);
      await refreshLibrary();
      return saved;
    },
    [refreshLibrary],
  );

  const deleteUnsaved = useCallback(
    async (id: string) => {
      try {
        await deleteUnsavedMusicItem(id);
      } catch (err) {
        setError(errorText(err));
      }
      await refreshLibrary();
    },
    [setError, refreshLibrary],
  );

  return { items, unsaved, saveUnsaved, deleteUnsaved, diskBytes, loaded, refreshLibrary, renameItem: (id: string, title: string) => patchItem(id, { title }), setTags: (id: string, tags: string[]) => patchItem(id, { tags }), deleteItems };
}
