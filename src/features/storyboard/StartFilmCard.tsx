/**
 * The start card at the top of the Studio Projects list (D0230): one box for the film's brief and one button, Start,
 * with the by-hand ways in beside it. Start makes the project from the brief (`briefHints.ts` reads its name and
 * format) and opens its Overview; the list page does the making, this card only asks.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { BRIEF_MAX, briefHints, canStart } from "./briefHints";
import { DEFAULT_RESOLUTION, RESOLUTION_ALIAS } from "./formatLogic";
import { useTextLimit } from "./flow/useTextLimit";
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
  /** The box's first text (tests). */
  initialBrief?: string;
  /** A quiet footnote at the card's foot (the beta note, STUDIO-17). */
  note?: string | null;
  onStart: (brief: string) => void;
  /** The New project dialog, on Blank or on one of its templates. */
  onByHand: (template?: "musicVideo" | "editor") => void;
}

export function StartFilmCard({ offline = false, working = false, error = null, chatModelInstalled = true, initialBrief = "", note = null, onStart, onByHand }: StartFilmCardProps) {
  const { t } = useTranslation("studio");
  const [brief, setBrief] = useState(initialBrief);
  const limit = useTextLimit(brief, BRIEF_MAX);
  const ready = canStart(brief) && !offline && !working;

  // What the words were read as, so a size or shape that was not understood shows before Start (D0230).
  const hints = brief.trim() ? briefHints(brief) : null;
  const size = hints?.resolution ?? DEFAULT_RESOLUTION;
  const length = hints?.seconds == null
    ? t("startFilm.read.noLength", { defaultValue: "no length said" })
    : hints.seconds % 60 === 0
      ? t("startFilm.read.minutes", { defaultValue: "about {n} min", n: hints.seconds / 60 })
      : t("startFilm.read.seconds", { defaultValue: "about {n} s", n: hints.seconds });
  const why = offline
    ? t("startFilm.why.offline", { defaultValue: "Start is off until the app's engine answers." })
    : !canStart(brief)
      ? t("startFilm.why.short", { defaultValue: "Write a few more words to start." })
      : null;
  // An empty box says nothing yet.
  const shownWhy = why && (brief.trim() || offline) ? why : null;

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
        {...limit.field}
        value={brief}
        autoFocus
        aria-labelledby="start-film-title"
        aria-describedby={`${limit.noticeId} start-film-read start-film-hint`}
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
      {limit.notice}
      <p className="start-film__read" id="start-film-read" aria-live="polite">
        {hints ? (
          <>
            <span className="muted-text">{t("startFilm.read.label", { defaultValue: "Read from your words:" })}</span>{" "}
            <strong>{`${hints.aspect ?? "16:9"} · ${RESOLUTION_ALIAS[size] ?? size} · ${length}`}</strong>
            <span className="muted-text">{" · "}{t("startFilm.read.name", { defaultValue: "named {name}", name: hints.name || t("startFilm.unnamed", { defaultValue: "A film" }) })}</span>
          </>
        ) : null}
      </p>
      <div className="start-film__go">
        <div className="start-film__notes" id="start-film-hint">
          <p className="muted-text">
            {t("startFilm.openHint", {
              defaultValue: "Opens the film's Overview with your words as its brief. Nothing renders until you ask.",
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
        <button type="button" className="primary-button start-film__start" disabled={!ready} aria-busy={working}
          aria-describedby={shownWhy ? "start-film-why" : undefined} onClick={start}>
          {t("startFilm.start", { defaultValue: "Start" })}
        </button>
      </div>
      {shownWhy ? <p className="muted-text start-film__why" id="start-film-why">{shownWhy}</p> : null}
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
      {note ? <p className="muted-text start-film__note">{note}</p> : null}
    </section>
  );
}
