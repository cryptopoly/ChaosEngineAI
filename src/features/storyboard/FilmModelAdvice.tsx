/**
 * What a film's model picker says under itself (the New project dialog and Film setup): what pictures the chosen
 * model takes, whether it is the recommended one, and, when a film has a cast or a clip must start from its still
 * and the model works from words alone, the notice that names the recommended model with one button to switch to
 * it or to get it. The catalogue rows and the way to the Models pages come from `FilmAdviceContext`, set once
 * around the Projects view.
 */
import { createContext, useContext } from "react";
import { useTranslation } from "react-i18next";
import { ModelAdviceLine, WordsOnlyNotice } from "../../components/studio/ModelAdvice";
import { recommendedFor } from "../../components/studio/adviceText";
import type { AdviceJob, ModelAdvicePick, PictureInput } from "../../types";

/** A catalogue row as the advice reads it. */
export interface AdvisedModel {
  id: string;
  name: string;
  pictureInput?: PictureInput;
  advice?: ModelAdvicePick[];
}

export interface FilmAdvice {
  /** Every catalogue row of the kind, installed or not. */
  image: AdvisedModel[];
  video: AdvisedModel[];
  /** Opens the kind's Models page, where a model is downloaded with a click. */
  onGet?: (kind: "image" | "video") => void;
}

export const FilmAdviceContext = createContext<FilmAdvice>({ image: [], video: [] });

export interface FilmModelAdviceProps {
  kind: "image" | "video";
  /** The chosen model id; null is Automatic. */
  value: string | null;
  /** The film has characters: the stills model should keep their look. */
  cast?: boolean;
  onPick: (id: string) => void;
}

export function FilmModelAdvice({ kind, value, cast = false, onPick }: FilmModelAdviceProps) {
  const { t } = useTranslation("studio");
  const advice = useContext(FilmAdviceContext);
  const rows = advice[kind];
  const job: AdviceJob = kind === "video" ? "clip-from-picture" : cast ? "pictures-look" : "pictures";
  const chosen = value ? rows.find((row) => row.id === value) ?? null : null;
  if (!chosen) {
    if (value || rows.length === 0) return null;
    return (
      <p className="muted-text">
        {kind === "video"
          ? t("advice.automaticClips", { defaultValue: "Automatic uses the best installed model that starts a clip from its picture." })
          : t("advice.automaticPictures", {
              defaultValue: "Automatic uses the quickest installed model, or for a film with a cast the best installed one that keeps a character's look.",
            })}
      </p>
    );
  }
  const takesNone = !chosen.pictureInput || chosen.pictureInput.use === "none" || chosen.pictureInput.use === "redraw";
  const recommended = recommendedFor(rows, job);
  const onGet = advice.onGet ? () => advice.onGet?.(kind) : undefined;
  if (takesNone && (kind === "video" || cast)) {
    return (
      <>
        <ModelAdviceLine pictureInput={chosen.pictureInput} row={chosen} jobs={[job]} />
        <WordsOnlyNotice model={chosen.name} about={kind === "video" ? "shot" : "cast"} recommended={recommended} onSwitch={onPick} onGet={onGet} />
      </>
    );
  }
  return <ModelAdviceLine pictureInput={chosen.pictureInput} row={chosen} jobs={[job]} suggest={recommended} onGet={onGet} />;
}
