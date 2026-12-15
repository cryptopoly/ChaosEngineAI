/** "Variations · 5": opens a shot's Variations panel. Shown once the shot has a take. */
import { useTranslation } from "react-i18next";
import type { StoryboardShot } from "../../../types";

export interface VariationsButtonProps {
  shot: StoryboardShot;
  onOpen: () => void;
  className?: string;
}

export function VariationsButton({ shot, onOpen, className }: VariationsButtonProps) {
  const { t } = useTranslation("studio");
  if (shot.takes.length === 0) return null;
  return (
    <button
      type="button"
      className={`secondary-button variations-button${className ? ` ${className}` : ""}`}
      title={t("variations.buttonTitle", { defaultValue: "Every picture and clip of this shot, to pick the one the film uses." })}
      onClick={onOpen}
    >
      {t("variations.button", { defaultValue: "Variations · {n}", n: shot.takes.length })}
    </button>
  );
}
