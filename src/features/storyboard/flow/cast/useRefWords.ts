/**
 * A text field of a reference (a style's words, a character's name or look) typed locally and saved on blur. The
 * field follows the project while it holds no unsaved typing, so a reload or an Undo shows through; a saved text
 * stays shown until the project carries it (no flicker back to the old words while the save lands).
 */
import { useCallback, useEffect, useState } from "react";

export interface RefWords {
  value: string;
  dirty: boolean;
  set: (text: string) => void;
  /** The text was saved: follow the project again once it carries this text. */
  saved: (text: string) => void;
}

export function useRefWords(server: string, key: string | null): RefWords {
  const [value, setValue] = useState(server);
  const [dirty, setDirty] = useState(false);
  const [pending, setPending] = useState<string | null>(null);

  useEffect(() => {
    setValue(server);
    setDirty(false);
    setPending(null);
  }, [key]); // a different reference: start from its words

  useEffect(() => {
    if (pending !== null) {
      if (server === pending) setPending(null);
      return;
    }
    if (!dirty) setValue(server);
  }, [server, dirty, pending]);

  const set = useCallback((text: string) => {
    setValue(text);
    setDirty(true);
    setPending(null);
  }, []);
  const saved = useCallback((text: string) => {
    setValue(text);
    setDirty(false);
    setPending(text);
  }, []);
  return { value, dirty, set, saved };
}
