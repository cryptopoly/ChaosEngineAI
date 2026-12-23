import i18next from "i18next";
import { useEffect, useRef } from "react";

/**
 * The Studios' "Write a prompt before generating.": returns the call that shows it. The message goes away as soon as
 * there is a prompt, typed or taken from an earlier result, instead of staying up through the next run.
 */
export function usePromptReminder(prompt: string, setError: (message: string | null) => void): () => void {
  const shown = useRef(false);
  const hasPrompt = prompt.trim().length > 0;
  useEffect(() => {
    if (!hasPrompt || !shown.current) return;
    shown.current = false;
    setError(null);
  }, [hasPrompt, setError]);
  return () => {
    shown.current = true;
    setError(i18next.t("studio:videoStudio.disabled.noPrompt", { defaultValue: "Write a prompt before generating." }));
  };
}
