/**
 * The start card at the top of the Studio Projects list (D0230): one box for the film's brief and one button, Start,
 * with the by-hand ways in beside it. Start makes the project from the brief (`briefHints.ts` reads its name and
 * format) and opens its Overview; the list page does the making, this card only asks.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { BRIEF_MAX, canStart } from "./briefHints";
import "./startFilm.css";

export interface StartFilmCardProps {
  /** The app's engine is not answering: nothing can be made yet. */
  offline?: boolean;
  /** A project is being made. */
  working?: boolean;
  /** Why the last Start failed. */
  error?: string | null;
  /** False when no chat model is installed: the card still starts and says where the model is handled. */
  chatModelInstalled?: boolean;
  onStart: (brief: string) => void;
  /** The New project dialog, on Blank or on one of its templates. */
  onByHand: (template?: "musicVideo" | "editor") => void;
}

export function StartFilmCard({ offline = false, working = false, error = null, chatModelInstalled = true, onStart, onByHand }: StartFilmCardProps) {
  const { t } = useTranslation("studio");
  const [brief, setBrief] = useState("");
  const ready = canStart(brief) && !offline && !working;

  function start() {
    if (ready) onStart(brief);
  }

  return (
    <section className="panel span-2 start-film" aria-labelledby="start-film-title">
      <h3 id="start-film-title" className="start-film__title">
        {t("startFilm.title", { defaultValue: "What film do you want to make?" })}
      </h3>
      <textarea
        className="text-area start-film__brief"
        rows={3}
        maxLength={BRIEF_MAX}
        value={brief}
        autoFocus
        aria-labelledby="start-film-title"
        aria-describedby="start-film-hint"
        aria-keyshortcuts="Meta+Enter Control+Enter"
        placeholder={t("startFilm.placeholder", {
          defaultValue:
            "A one-minute trailer for a puppet fantasy film. One lead character who looks the same in every shot. A tense score. The title at the end. 1080p.",
        })}
        onChange={(event) => setBrief(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
            event.preventDefault();
            start();
          }
        }}
      />
      <div className="start-film__go">
        <div className="start-film__notes" id="start-film-hint">
          <p className="muted-text">
            {t("startFilm.hint", {
              defaultValue: "The project lead (a chat model on this computer) plans it with you. Nothing renders until you approve.",
            })}
          </p>
          {chatModelInstalled ? null : (
            <p className="muted-text">
              {t("startFilm.noChatModel", {
                defaultValue: "No chat model is installed yet. You can still start: the next screen shows what to download.",
              })}
            </p>
          )}
        </div>
        <button type="button" className="primary-button start-film__start" disabled={!ready} aria-busy={working} onClick={start}>
          {t("startFilm.start", { defaultValue: "Start" })}
        </button>
      </div>
      {error ? (
        <div className="callout error" role="alert">
          <p>{t("startFilm.failed", { defaultValue: "The project could not be started." })}</p>
          <details className="debug-details">
            <summary>{t("error.technicalDetails", { defaultValue: "Technical details" })}</summary>
            <pre>{error}</pre>
          </details>
        </div>
      ) : null}
      <div className="start-film__by-hand">
        <span className="muted-text">{t("startFilm.byHand", { defaultValue: "Or start by hand:" })}</span>
        <button type="button" className="secondary-button" onClick={() => onByHand()}>
          {t("startFilm.blank", { defaultValue: "Blank or template" })}
        </button>
        <button type="button" className="secondary-button" onClick={() => onByHand("musicVideo")}>
          {t("startFilm.musicVideo", { defaultValue: "Music video" })}
        </button>
        <button type="button" className="secondary-button" onClick={() => onByHand("editor")}>
          {t("storyProjects.editOwn", { defaultValue: "Edit my own files" })}
        </button>
      </div>
    </section>
  );
}
