/**
 * What a film's model picker says under itself (the New project dialog and Film setup): what pictures the chosen
 * model takes, whether it is the recommended one, and, when the model works from words alone, the notice that
 * names the recommended model with one button to switch to it or to get it. A film's shots share people and
 * places, so its pictures job is always the one that keeps a character's look, cast or no cast yet. With
 * `notice` off (the lead's setup panel is on screen and says it) the same model and button show as one plain line.
 * When the chosen model, or the recommended one on the disk while the picker is on Automatic, waits for its engine, that
 * is said here too, with stable-diffusion.cpp's Install button (D0297); on Automatic another one on the disk that waits
 * gets a quiet line.
 * The catalogue rows and the way to the Models pages come from `FilmAdviceContext`, set once around the Projects
 * view.
 */
import { createContext, useContext } from "react";
import { useTranslation } from "react-i18next";
import { EngineMissingNotice, HAS_OWN_BANNER } from "../../components/EngineMissingNotice";
import { ModelAdviceLine, WordsOnlyNotice } from "../../components/studio/ModelAdvice";
import { recommendedFor } from "../../components/studio/adviceText";
import type { AdviceJob, EngineMissing, ModelAdvicePick, PictureInput } from "../../types";
import { waitingText } from "./WaitingModelHelp";

/** A catalogue row as the advice reads it. */
export interface AdvisedModel {
  id: string;
  name: string;
  pictureInput?: PictureInput;
  advice?: ModelAdvicePick[];
  engineMissing?: EngineMissing | null;
  availableLocally?: boolean;
  fit?: { status: string } | null;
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
  /** The film has characters already: the notice then speaks of their pictures. */
  cast?: boolean;
  /** False where another part of the screen already carries the notice for this model. */
  notice?: boolean;
  /** False where the picker's own Automatic entry already says what it picks (Film setup). */
  automaticHint?: boolean;
  onPick: (id: string) => void;
}

export function FilmModelAdvice({ kind, value, cast = false, notice = true, automaticHint = true, onPick }: FilmModelAdviceProps) {
  const { t } = useTranslation("studio");
  const advice = useContext(FilmAdviceContext);
  const rows = advice[kind];
  const job: AdviceJob = kind === "video" ? "clip-from-picture" : "pictures-look";
  const chosen = value ? rows.find((row) => row.id === value) ?? null : null;
  const recommended = recommendedFor(rows, job);
  if (!chosen) {
    if (value || rows.length === 0) return null;
    const recommendedWaits = recommended?.installed ? recommended.engineMissing : null;
    const waits = (gap: EngineMissing | null | undefined): gap is EngineMissing => Boolean(gap && !HAS_OWN_BANNER.has(gap.engine));
    const other = waits(recommendedWaits) ? undefined : rows.find((row) => row.availableLocally && waits(row.engineMissing) && row.fit?.status !== "wont-fit");
    return (
      <>
        {automaticHint ? (
          <p className="muted-text">
            {kind === "video"
              ? t("advice.automaticClips", { defaultValue: "Automatic uses the best installed model that starts a clip from its picture." })
              : t("advice.automaticPictures", {
                  defaultValue: "Automatic uses the best installed model that keeps a character's look, or the quickest one when none is installed.",
                })}
          </p>
        ) : null}
        {recommended && recommendedWaits ? (
          <EngineMissingNotice
            key={recommended.id}
            gap={recommendedWaits}
            text={t("engineMissing.recommendedWaits", {
              model: recommended.name,
              engine: recommendedWaits.name,
              defaultValue: "{model} is the recommended model here. It runs on the {engine} engine, which is not installed yet.",
            })}
          />
        ) : null}
        {other?.engineMissing ? (
          <EngineMissingNotice key={other.id} quiet gap={other.engineMissing} text={waitingText({ id: other.id, name: other.name, engineMissing: other.engineMissing })} />
        ) : null}
      </>
    );
  }
  const takesNone = !chosen.pictureInput || chosen.pictureInput.use === "none" || chosen.pictureInput.use === "redraw";
  const onGet = advice.onGet ? () => advice.onGet?.(kind) : undefined;
  if (takesNone && notice) {
    return (
      <>
        <ModelAdviceLine pictureInput={chosen.pictureInput} row={chosen} jobs={[job]} />
        <EngineMissingNotice key={chosen.id} gap={chosen.engineMissing} />
        <WordsOnlyNotice model={chosen.name} about={kind === "video" ? "shot" : cast ? "cast" : "film"} recommended={recommended} onSwitch={onPick} onGet={onGet} />
      </>
    );
  }
  return (
    <>
      <ModelAdviceLine pictureInput={chosen.pictureInput} row={chosen} jobs={[job]} suggest={recommended} onGet={onGet} onSwitch={onPick} offerInstalled />
      <EngineMissingNotice key={chosen.id} gap={chosen.engineMissing} />
    </>
  );
}
