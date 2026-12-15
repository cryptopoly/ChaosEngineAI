/** One request to the writer (the loaded chat model) at a time from a button: busy while it answers, its error. */
import { useCallback, useState } from "react";
import { useTranslation } from "react-i18next";
import type { PlanChatDeps } from "../../planChatDeps";
import { usePlanStatus } from "../../usePlan";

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

/**
 * Why the writer's buttons on Style and Cast are off (review m2): no chat model loaded, or none installed; null while
 * unknown or loaded, so a button is never held back by a slow status.
 */
export function useWriterOff(projectId: string, chat: PlanChatDeps | undefined): string | null {
  const { t } = useTranslation("studio");
  const { status } = usePlanStatus(projectId, chat?.loadedChatModel ?? "");
  if (status === null || status.chatModel) return null;
  return (chat?.chatModels ?? []).length > 0
    ? t("flow.style.noWriterLoaded", { defaultValue: "No chat model is loaded. Load one under Writer on Overview, or in Chat, and the writer can write." })
    : t("flow.shots.noWriterInstalled", { defaultValue: "No chat model is installed. Get one under Chat > Models and the writer can write." });
}
