/**
 * What a model picker says under itself: one line on what pictures the chosen model takes, and a "Recommended"
 * mark with the catalogue's reason when it is the pick for the job on this computer. Under a model that works from
 * words alone it names the model that does take pictures, with one button. `WordsOnlyNotice` is the
 * notice nobody can miss once a picture or a cast is in play and the chosen model works from words alone: it names
 * the recommended model and has one button to switch to it, or to get it when it is not installed.
 */
import { useTranslation } from "react-i18next";
import type { AdviceJob, ModelAdvicePick, PictureInput } from "../../types";
import { formatGb } from "../RunEstimateStrip";
import { adviceBeforeText, adviceFitText, adviceLicenceText, adviceOf, adviceReason, pictureInputText } from "./adviceText";
import "./studio.css";

type TFn = (key: string, options: Record<string, unknown>) => string;

export interface ModelAdviceLineProps {
  /** Omit for a kind of model that never takes pictures (music): the line is then left out. */
  pictureInput?: PictureInput | null;
  showPictureInput?: boolean;
  row: { id: string; advice?: ModelAdvicePick[] } | null;
  /** The jobs this picker is for; the row's recommendation for one of them is shown. */
  jobs: readonly AdviceJob[];
  /** The job's recommended model when it is not the chosen one: named, with a button to get it when it is not
   * installed, or to switch to it when it is and `offerInstalled` is given. */
  suggest?: ModelAdvicePick | null;
  onGet?: (pick: ModelAdvicePick) => void;
  /** The pick for the job that uses pictures: named under a words-only model, so the way to use a picture is in view. */
  forPictures?: ModelAdvicePick | null;
  /** Choose a named model that is installed. */
  onSwitch?: (id: string) => void;
  /** Name the recommended model also when it is installed, with a button to switch to it (a film's own models). */
  offerInstalled?: boolean;
  /** One muted "Better options: N" line that opens the advice, instead of the advice in full above the form (Image
   * Studio, MEDIA-15). The words-only line is never amber here: the model works, it just takes no pictures. */
  quiet?: boolean;
}

function GetLabel({ pick }: { pick: ModelAdvicePick }) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  return (
    <>
      {pick.sizeGb
        ? t("advice.getSized", { model: pick.name, size: formatGb(tf, pick.sizeGb), defaultValue: "Get {model} ({size})" })
        : t("advice.get", { model: pick.name, defaultValue: "Get {model}" })}
    </>
  );
}

export function ModelAdviceLine({ pictureInput, showPictureInput = true, row, jobs, suggest, onGet, forPictures, onSwitch, offerInstalled, quiet = false }: ModelAdviceLineProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  if (!row) return null;
  const pick = adviceOf(row, jobs);
  const licence = pick ? adviceLicenceText(tf, pick) : null;
  const wordsOnly = !pictureInput || pictureInput.use === "none";
  const other = suggest && (!suggest.installed || offerInstalled) && suggest.id !== row.id && pick?.pick !== "best" ? suggest : null;
  const otherLicence = other ? adviceLicenceText(tf, other) : null;
  const otherBefore = other ? adviceBeforeText(tf, other) : null;
  const pointer = showPictureInput && wordsOnly && forPictures && forPictures.id !== row.id ? forPictures : null;
  const pointerBefore = pointer ? adviceBeforeText(tf, pointer) : null;
  if (!showPictureInput && !pick && !other) return null;
  const better = pick?.pick === "best" ? pick.better ?? null : null;
  const options = new Set([pointer?.id, other?.id, better ? `better:${better.name}` : undefined].filter(Boolean)).size;
  const advice = (
    <>
      {showPictureInput ? (
        <p className={`model-advice__pictures${wordsOnly && !quiet ? " model-advice__pictures--none" : ""}`}>{pictureInputText(tf, pictureInput)}</p>
      ) : null}
      {pointer ? (
        <p className="model-advice__pick">
          <span>
            {t("advice.forPictures", { model: pointer.name, defaultValue: "To use your pictures, choose {model}." })}
            {pointerBefore ? ` ${pointerBefore}` : ""}
          </span>
          {pointer.installed && onSwitch && other?.id !== pointer.id ? (
            <button type="button" className="secondary-button model-advice__get" onClick={() => onSwitch(pointer.id)}>
              {t("advice.switchTo", { model: pointer.name, defaultValue: "Switch to {model}" })}
            </button>
          ) : null}
          {!pointer.installed && onGet && other?.id !== pointer.id ? (
            <button type="button" className="secondary-button model-advice__get" onClick={() => onGet(pointer)}>
              <GetLabel pick={pointer} />
            </button>
          ) : null}
        </p>
      ) : null}
      {pick ? (
        <p className="model-advice__pick">
          <span className={`badge ${pick.pick === "best" ? "accent" : "muted"}`}>
            {pick.pick === "best"
              ? t("advice.recommended", { defaultValue: "Recommended" })
              : t("advice.faster", { defaultValue: "Faster" })}
          </span>
          <span>
            {adviceReason(pick)}
            {adviceFitText(tf, pick)}
            {licence ? ` ${licence}` : ""}
          </span>
        </p>
      ) : null}
      {pick?.pick === "best" && pick.better ? (
        <p className="model-advice__pick model-advice__better">
          <span>{t("advice.betterTight", { model: pick.better.name, defaultValue: "Better, but tight here: {model}." })}</span>
        </p>
      ) : null}
      {other ? (
        <p className="model-advice__pick">
          <span className="badge muted">{t("advice.recommended", { defaultValue: "Recommended" })}</span>
          <span>
            {other.installed
              ? t("advice.installedOther", { model: other.name, reason: adviceReason(other), defaultValue: "{model}. {reason}" })
              : t("advice.notInstalled", { model: other.name, reason: adviceReason(other), defaultValue: "{model}, not installed. {reason}" })}
            {adviceFitText(tf, other)}
            {otherLicence ? ` ${otherLicence}` : ""}
            {otherBefore ? ` ${otherBefore}` : ""}
          </span>
          {other.installed && onSwitch ? (
            <button type="button" className="secondary-button model-advice__get" onClick={() => onSwitch(other.id)}>
              {t("advice.switchTo", { model: other.name, defaultValue: "Switch to {model}" })}
            </button>
          ) : null}
          {!other.installed && onGet ? (
            <button type="button" className="secondary-button model-advice__get" onClick={() => onGet(other)}>
              <GetLabel pick={other} />
            </button>
          ) : null}
        </p>
      ) : null}
    </>
  );
  if (quiet && options > 0) {
    return (
      <details className="model-advice model-advice--quiet">
        <summary className="model-advice__summary">{t("advice.betterOptions", { count: options, defaultValue: "Better options: {count}" })}</summary>
        {advice}
      </details>
    );
  }
  return <div className="model-advice">{advice}</div>;
}

export interface WordsOnlyNoticeProps {
  /** The chosen model's name. */
  model: string;
  /** What is being left out: a picture added in a Studio, a clip's start picture, or a film's cast. */
  about: "picture" | "start" | "cast" | "shot" | "film";
  /** The catalogue's pick for the job that uses the pictures; null when none runs on this computer. */
  recommended: ModelAdvicePick | null;
  /** Choose the recommended model (it is installed). */
  onSwitch?: (id: string) => void;
  /** Open where the recommended model is downloaded (it is not installed). Nothing downloads without a click there. */
  onGet?: (pick: ModelAdvicePick) => void;
  /** Take the pictures away instead (a Studio), so the notice goes. */
  onRemove?: () => void;
}

export function WordsOnlyNotice({ model, about, recommended, onSwitch, onGet, onRemove }: WordsOnlyNoticeProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const body = {
    picture: t("advice.wordsOnlyPicture", { defaultValue: "It works from words only, so the picture you added is left out." }),
    start: t("advice.wordsOnlyStart", { defaultValue: "It makes clips from words only, so your start picture is left out." }),
    shot: t("advice.wordsOnlyShot", { defaultValue: "It makes clips from words only, so a shot's clip cannot start from its picture." }),
    film: t("advice.wordsOnlyFilm", { defaultValue: "It makes pictures from words only, so the characters may look different in each shot." }),
    cast: t("advice.wordsOnlyCast", {
      defaultValue: "It works from words only, so your cast's pictures are left out and each character is only described in words.",
    }),
  }[about];
  const licence = recommended ? adviceLicenceText(tf, recommended) : null;
  const before = recommended ? adviceBeforeText(tf, recommended) : null;
  const remove = onRemove ? (
    <button type="button" className="secondary-button" onClick={onRemove}>
      {t("advice.removePictures", { defaultValue: "Remove the pictures" })}
    </button>
  ) : null;
  return (
    <div className="callout warning model-advice-notice" role="status">
      <strong>
        {about === "cast"
          ? t("advice.castTitle", { model, defaultValue: "{model} cannot keep your cast's look" })
          : about === "film"
            ? t("advice.filmTitle", { model, defaultValue: "{model} cannot keep a character's look" })
            : about === "shot"
              ? t("advice.shotTitle", { model, defaultValue: "{model} cannot start a clip from a picture" })
              : t("advice.wordsOnlyTitle", { model, defaultValue: "{model} cannot use your pictures" })}
      </strong>
      <p>{body}</p>
      {recommended ? (
        <>
          <p>
            {t("advice.recommendedIs", { model: recommended.name, reason: adviceReason(recommended), defaultValue: "Recommended: {model}. {reason}" })}
            {licence ? ` ${licence}` : ""}
            {before ? ` ${before}` : ""}
          </p>
          <div className="button-row">
            {recommended.installed && onSwitch ? (
              <button type="button" className="primary-button" onClick={() => onSwitch(recommended.id)}>
                {t("advice.switchTo", { model: recommended.name, defaultValue: "Switch to {model}" })}
              </button>
            ) : null}
            {!recommended.installed && onGet ? (
              <button type="button" className="primary-button" onClick={() => onGet(recommended)}>
                <GetLabel pick={recommended} />
              </button>
            ) : null}
            {remove}
          </div>
        </>
      ) : (
        <>
          <p>{t("advice.noneRuns", { defaultValue: "No model that can use pictures fits this computer." })}</p>
          {remove ? <div className="button-row">{remove}</div> : null}
        </>
      )}
    </div>
  );
}
