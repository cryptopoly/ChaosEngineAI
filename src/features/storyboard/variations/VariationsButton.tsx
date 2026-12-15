/** "Variations · 5" (or "Variations" where the count is beside it): opens a shot's Variations panel. Shown once the shot has a take. */
import { useTranslation } from "react-i18next";
import type { StoryboardShot } from "../../../types";

export interface VariationsButtonProps {
  shot: StoryboardShot;
  onOpen: () => void;
  className?: string;
  /** False where the take count is already shown beside the button. Default true. */
  showCount?: boolean;
}

export function VariationsButton({ shot, onOpen, className, showCount = true }: VariationsButtonProps) {
  const { t } = useTranslation("studio");
  if (shot.takes.length === 0) return null;
  return (
    <button
      type="button"
      className={`secondary-button variations-button${className ? ` ${className}` : ""}`}
      title={t("variations.buttonTitle", { defaultValue: "Every picture and clip of this shot, to pick the one the film uses." })}
      onClick={onOpen}
    >
      {showCount
        ? t("variations.button", { defaultValue: "Variations · {n}", n: shot.takes.length })
        : t("variations.buttonPlain", { defaultValue: "Variations" })}
    </button>
  );
}
