/**
 * The model pickers of a film (the Models card on Overview, the New project dialog): one select with Automatic first,
 * each still model with its time per still at the project size, and the words of Automatic for a still model (the
 * model that keeps a character's look when one is installed).
 */
import { useContext, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardStillModels } from "../../api/storyboard";
import { formatDuration } from "../../components/RunEstimateStrip";
import { FilmAdviceContext } from "./FilmModelAdvice";
import { stillModelPick } from "./storyboardLogic";

export interface ModelChoice {
  id: string;
  name: string;
}

export type TFn = (key: string, options: Record<string, unknown>) => string;

export function ModelSelect({
  label,
  value,
  choices,
  disabled,
  onChange,
  automaticLabel,
  secondsOf,
  hint,
  icon,
  lostName,
}: {
  label: string;
  /** A small monochrome icon before the label. */
  icon?: ReactNode;
  value: string | null;
  choices: ModelChoice[];
  disabled: boolean;
  onChange: (id: string | null) => void;
  automaticLabel?: string;
  /** Seconds per still of a choice, shown after its name. */
  secondsOf?: (id: string) => number | null;
  hint?: string | null;
  /** The chosen model is not offered on this computer any more: its name. */
  lostName?: string;
}) {
  const { t } = useTranslation("studio");
  const known = value == null || choices.some((choice) => choice.id === value);
  // A chosen model that is not installed: its catalogue name, never its repo id (design review m6).
  const advice = useContext(FilmAdviceContext);
  const missingName = !known && value ? [...advice.image, ...advice.video].find((row) => row.id === value)?.name : undefined;
  const timed = (choice: ModelChoice) => {
    const seconds = secondsOf?.(choice.id);
    return seconds != null
      ? t("board.defaults.modelTimed", { defaultValue: "{name} · about {time} per still", name: choice.name, time: formatDuration(t as unknown as TFn, seconds) })
      : choice.name;
  };
  return (
    <label className="control-stack">
      <span className="eyebrow">{icon}{label}</span>
      <select className="text-input" value={value ?? ""} disabled={disabled} onChange={(event) => onChange(event.target.value || null)}>
        <option value="">{automaticLabel ?? t("board.defaults.automatic", { defaultValue: "Automatic (an installed model)" })}</option>
        {!known && value ? (
          <option value={value}>
            {missingName
              ? t("flow.overview.models.notInstalled", { defaultValue: "{name} (not installed)", name: missingName })
              : lostName ? t("flow.overview.models.notOffered", { defaultValue: "{name} (no longer offered)", name: lostName }) : value}
          </option>
        ) : null}
        {choices.map((choice) => (
          <option key={choice.id} value={choice.id}>{timed(choice)}</option>
        ))}
      </select>
      {hint ? <span className="muted-text">{hint}</span> : null}
    </label>
  );
}

/** The Automatic entry and the hint under a still model select: which model it is and its time per still. */
export function stillLabels(t: TFn, models: StoryboardStillModels | null, saved: string | null | undefined, which: "fast" | "quality") {
  const pick = stillModelPick(models?.models ?? [], saved, models?.[which] ?? null);
  const automaticLabel = models?.[which]
    ? which === "fast" && models.fastKeepsLook
      ? t("board.defaults.automaticLook", { defaultValue: "Automatic: keeps a character's look ({name})", name: stillModelPick(models.models, null, models.fast).name })
      : which === "fast"
      ? t("board.defaults.automaticFast", { defaultValue: "Automatic: fastest ({name})", name: stillModelPick(models.models, null, models.fast).name })
      : t("board.defaults.automaticQuality", { defaultValue: "Automatic: best quality ({name})", name: stillModelPick(models.models, null, models.quality).name })
    : undefined;
  const hint =
    pick.seconds != null
      ? t("board.defaults.stillTime", {
          defaultValue: "{name}: about {time} per still at {width} × {height}",
          name: pick.name,
          time: formatDuration(t, pick.seconds),
          width: models?.width,
          height: models?.height,
        })
      : null;
  return { automaticLabel, hint };
}
