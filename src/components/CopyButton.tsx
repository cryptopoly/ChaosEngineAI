import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

interface CopyButtonProps {
  /** The text put on the clipboard (the real one, even where the screen shows it masked). */
  text: string;
  /** The button's label before it is pressed; "Copy" by default. */
  label?: string;
  className?: string;
  disabled?: boolean;
}

/** A Copy button that says "Copied" for two seconds, or that the copy failed. */
export function CopyButton({ text, label, className = "secondary-button", disabled }: CopyButtonProps) {
  const { t } = useTranslation("common");
  const [status, setStatus] = useState<"idle" | "copied" | "failed">("idle");
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);

  async function copy() {
    let next: "copied" | "failed" = "copied";
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      next = "failed";
    }
    setStatus(next);
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => setStatus("idle"), 2000);
  }

  const idleLabel = label ?? t("actions.copy", { defaultValue: "Copy" });
  return (
    <button className={className} type="button" disabled={disabled} onClick={() => void copy()}>
      <span aria-live="polite">
        {status === "copied"
          ? t("actions.copied", { defaultValue: "Copied" })
          : status === "failed"
            ? t("actions.copyFailed", { defaultValue: "Could not copy" })
            : idleLabel}
      </span>
    </button>
  );
}
