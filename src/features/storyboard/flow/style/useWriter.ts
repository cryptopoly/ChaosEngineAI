/** One request to the writer (the loaded chat model) at a time from a button: busy while it answers, its error. */
import { useCallback, useState } from "react";

export function describeError(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export interface UseWriter {
  busy: boolean;
  error: string | null;
  run: <T>(ask: () => Promise<T>) => Promise<T | null>;
}

export function useWriter(): UseWriter {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const run = useCallback(async <T,>(ask: () => Promise<T>): Promise<T | null> => {
    setBusy(true);
    setError(null);
    try {
      return await ask();
    } catch (err) {
      setError(describeError(err));
      return null;
    } finally {
      setBusy(false);
    }
  }, []);
  return { busy, error, run };
}
