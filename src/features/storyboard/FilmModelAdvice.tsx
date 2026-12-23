/**
 * What a film's model picker says under itself (the New project dialog and Film setup): what pictures the chosen
 * model takes, whether it is the recommended one, and, when the model works from words alone, the notice that
 * names the recommended model with one button to switch to it or to get it. A film's shots share people and
 * places, so its pictures job is always the one that keeps a character's look, cast or no cast yet. With
 * `notice` off (the lead's setup panel is on screen and says it) the same model and button show as one plain line.
 * When the chosen model, or the recommended one on the disk while the picker is on Automatic, waits for its engine, that
 * is said here too, with stable-diffusion.cpp's Install button (D0297); on Automatic another one on the disk that waits
 * gets a quiet line. A picture and a clip model that wait for the same program are named together under the clips.
 * The catalogue rows and the way to the Models pages come from `FilmAdviceContext`, set once around the Projects
 * view.
 */
import { createContext, useContext } from "react";
import { useTranslation } from "react-i18next";
import { EngineMissingNotice, HAS_OWN_BANNER } from "../../components/EngineMissingNotice";
import { ModelAdviceLine, WordsOnlyNotice } from "../../components/studio/ModelAdvice";
import { recommendedFor } from "../../components/studio/adviceText";
import type { AdviceJob, EngineMissing, ModelAdvicePick, PictureInput, TooLarge } from "../../types";
import { waitingBothText, waitingText } from "./WaitingModelHelp";

/** A catalogue row as the advice reads it. */
export interface AdvisedModel {
  id: string;
  name: string;
  pictureInput?: PictureInput;
  advice?: ModelAdvicePick[];
  engineMissing?: EngineMissing | null;
  availableLocally?: boolean;
  fit?: ({ status: string } & Partial<TooLarge>) | null;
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
  /** The same of the film's other picker: clips for pictures, pictures for clips. */
  other: string | null;
  /** The film has characters already: the notice then speaks of their pictures. */
  cast?: boolean;
  /** False where another part of the screen already carries the notice for this model. */
  notice?: boolean;
  /** False where the picker's own Automatic entry already says what it picks (Film setup). */
  automaticHint?: boolean;
  /** True where nothing beside it says that the chosen model is larger than all the memory (New project). */
  saysCannotRun?: boolean;
  onPick: (id: string) => void;
}

const JOBS = { image: "pictures-look", video: "clip-from-picture" } as const;

/** The model that waits for an engine without a banner of its own: the chosen one; on Automatic the recommended one, or
 * quietly another one on the disk. */
function waitingFor(rows: AdvisedModel[], job: AdviceJob, value: string | null) {
  const waits = (gap: EngineMissing | null | undefined): gap is EngineMissing => Boolean(gap && !HAS_OWN_BANNER.has(gap.engine));
  if (value) {
    const chosen = rows.find((row) => row.id === value);
    if (!chosen || !waits(chosen.engineMissing) || chosen.fit?.overTotal) return null; // the engine would not help
    const { needGb = null, usableGb = null } = chosen.fit ?? {};
    const tooLarge = chosen.fit?.status === "wont-fit" ? { needGb, usableGb } : undefined;
    return { id: chosen.id, name: chosen.name, engineMissing: chosen.engineMissing, tooLarge, as: "chosen" as const };
  }
  const recommended = recommendedFor(rows, job);
  if (recommended?.installed && waits(recommended.engineMissing)) {
    return { id: recommended.id, name: recommended.name, engineMissing: recommended.engineMissing, as: "recommended" as const };
  }
  const other = rows.find((row) => row.availableLocally && waits(row.engineMissing) && row.fit?.status !== "wont-fit");
  return other && waits(other.engineMissing) ? { id: other.id, name: other.name, engineMissing: other.engineMissing, as: "other" as const } : null;
}

export function FilmModelAdvice({ kind, value, other, cast = false, notice = true, automaticHint = true, saysCannotRun = false, onPick }: FilmModelAdviceProps) {
  const { t } = useTranslation("studio");
  const advice = useContext(FilmAdviceContext);
  const rows = advice[kind];
  const job: AdviceJob = JOBS[kind];
  const chosen = value ? rows.find((row) => row.id === value) ?? null : null;
  const recommended = recommendedFor(rows, job);
  const mine = waitingFor(rows, job, value);
  const otherKind = kind === "video" ? "image" : "video";
  const theirs = waitingFor(advice[otherKind], JOBS[otherKind], other);
  const both = mine && theirs ? (kind === "video" ? waitingBothText(theirs, mine) : waitingBothText(mine, theirs)) : null;
  const cannotRun = saysCannotRun && chosen?.availableLocally && chosen.fit?.overTotal
    ? <p className="callout warning" role="status">{waitingText({ id: chosen.id, name: chosen.name, tooLarge: { needGb: chosen.fit.needGb ?? null, usableGb: chosen.fit.usableGb ?? null, overTotal: true } })}</p>
    : null;
  const engine = mine && !(both && kind === "image") ? (
    <EngineMissingNotice
      key={mine.id}
      quiet={mine.as === "other" && (!both || theirs?.as === "other")}
      gap={mine.engineMissing}
      text={both ?? (mine.as === "chosen"
        ? mine.tooLarge ? waitingText(mine) : undefined
        : mine.as === "recommended" && !mine.engineMissing.minBuild
          ? t("engineMissing.recommendedWaits", {
              model: mine.name,
              engine: mine.engineMissing.name,
              defaultValue: "{model} is the recommended model here. It runs on the {engine} engine, which is not installed yet.",
            })
          : waitingText(mine))}
    />
  ) : null;
  if (!chosen) {
    if (value || rows.length === 0) return null;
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
        {engine}
      </>
    );
  }
  const takesNone = !chosen.pictureInput || chosen.pictureInput.use === "none" || chosen.pictureInput.use === "redraw";
  const onGet = advice.onGet ? () => advice.onGet?.(kind) : undefined;
  if (takesNone && notice) {
    return (
      <>
        <ModelAdviceLine pictureInput={chosen.pictureInput} row={chosen} jobs={[job]} />
        {cannotRun}
        {engine}
        <WordsOnlyNotice model={chosen.name} about={kind === "video" ? "shot" : cast ? "cast" : "film"} recommended={recommended} onSwitch={onPick} onGet={onGet} />
      </>
    );
  }
  return (
    <>
      <ModelAdviceLine pictureInput={chosen.pictureInput} row={chosen} jobs={[job]} suggest={recommended} onGet={onGet} onSwitch={onPick} offerInstalled />
      {cannotRun}
      {engine}
    </>
  );
}
