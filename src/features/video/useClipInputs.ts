/**
 * What the page knows of the files a clip starts from: the start picture's size with a small copy of it, and the
 * vocal's length. Each file is read once, when it is picked; one the backend cannot use says why.
 */
import { useEffect, useState } from "react";
import { readClipPicture, readVocalSeconds } from "../../api/video";
import { isTransientNetworkError } from "../../utils/runtime";

export interface InputFacts<T> {
  facts: T | null;
  /** Why the file cannot be used, when the backend said so. */
  problem: string | null;
}

const NOTHING = { facts: null, problem: null };

function useFacts<T>(path: string | null | undefined, read: (path: string) => Promise<T>): InputFacts<T> {
  const [answer, setAnswer] = useState<{ path: string } & InputFacts<T>>();
  useEffect(() => {
    if (!path) return;
    let current = true;
    read(path).then(
      (facts) => current && setAnswer({ path, facts, problem: null }),
      (error: unknown) => current && setAnswer({ path, facts: null, problem: error instanceof Error && !isTransientNetworkError(error) ? error.message : null }),
    );
    return () => {
      current = false;
    };
  }, [path, read]);
  return answer && answer.path === path ? answer : NOTHING;
}

export type PictureFacts = Awaited<ReturnType<typeof readClipPicture>>;

export const useClipPicture = (path: string | null | undefined) => useFacts(path, readClipPicture);

export const useVocalLength = (path: string | null | undefined) => useFacts(path, readVocalSeconds);
