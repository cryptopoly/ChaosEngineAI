/**
 * "Your film" on Overview (studio flow, WP1): the name, the brief with "Tidy it up for me" (offered as Use this or
 * Keep mine, nothing changes until Use this), the length (15 s to 5 min, or any length from 5 to 600 s), the shot
 * list template (B1492, `TemplateRow`), the size with what fits this computer, the shape and the frame rate. Text saves on blur, the rest at once, each as an ordinary op
 * so Undo works. It merges what the lead's setup and Film setup asked before.
 */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { LeadReady } from "../../../../api/storyboardLead";
import { tidyStoryboardBrief } from "../../../../api/storyboardOverview";
import type { StoryboardProject } from "../../../../types";
import { filmLength } from "../../filmLength";
import { FormatFields } from "../../FormatFields";
import { fitContext, formatPatch, type VideoFitSource } from "../../formatLogic";
import { briefName, givenTitle, isDescription } from "../../briefName";
import { suggestedBrief } from "../../lead/briefSuggestion";
import { LENGTH_CHOICES, planOf } from "../../planLogic";
import { PlanSuggestion } from "../../PlanSuggestion";
import { songLength } from "../../song/songLogic";
import { failureOf, useElapsed } from "../../usePlan";
import type { UseStoryboardResult } from "../../useStoryboard";
import { useUnsavedText } from "../../useUnsavedText";
import { Icon } from "./icons";
import { lengthText, MAX_FILM_SECONDS, MIN_FILM_SECONDS, otherLength } from "./overviewLogic";
import { SizeRow } from "./SizeRow";
import { TemplateRow } from "./TemplateRow";

export interface FilmCardProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  ready: LeadReady | null;
  videoFit?: VideoFitSource;
  onUseSize: (resolution: string) => void;
  onFormat: (patch: { defaults: Record<string, unknown> }) => void;
}

/** Text that follows the project when it changes elsewhere (Undo, another window), and saves on blur. */
function useSavedText(value: string): [string, (text: string) => void, { current: string }] {
  const [text, setText] = useState(value);
  const saved = useRef(value);
  useEffect(() => {
    if (value !== saved.current) {
      saved.current = value;
      setText(value);
    }
  }, [value]);
  return [text, setText, saved];
}

export function FilmCard({ story, project, ready, videoFit, onUseSize, onFormat }: FilmCardProps) {
  const { t } = useTranslation("studio");
  const plan = planOf(project);
  const d = project.defaults;
  const busy = story.busy;

  const titleAsk = story.guide?.titleAsk ?? null;
  // A name taken from the brief's own words that the end card shows: worth a look, though it may well be the title.
  const nameFromBrief = Boolean(project.export.endCard) && !project.export.endText?.trim() && !givenTitle(plan.brief) && project.name === briefName(plan.brief);
  const [name, setName, savedName] = useSavedText(project.name);
  const nameUnsaved = useUnsavedText("overview:name", {
    text: name,
    dirty: name !== savedName.current,
    // A card that waited for a title (ST-15) goes on with it, in the same Undo step.
    send: (text) => story.op("edit_project", {
      name: text,
      ...(titleAsk && !titleAsk.on && !isDescription(text) ? { export: Object.fromEntries(titleAsk.cards.map((card) => [card, true])) } : {}),
    }),
    restore: setName,
  });
  function saveName() {
    const next = name.trim();
    if (!next || next === savedName.current) return setName(savedName.current);
    savedName.current = next;
    nameUnsaved.save(next);
  }

  const [brief, setBrief, savedBrief] = useSavedText(plan.brief);
  const briefUnsaved = useUnsavedText("overview:brief", {
    text: brief,
    dirty: brief !== savedBrief.current,
    send: (text) => story.op("set_plan", { brief: text }),
    restore: setBrief,
  });
  function saveBrief(text = brief) {
    if (text === savedBrief.current) return;
    savedBrief.current = text;
    briefUnsaved.save(text);
  }

  // What the writer offers: a tidied brief, or for a project with none an old Studio chat's first message.
  const [offer, setOffer] = useState<{ text: string; from: "writer" | "chat" } | null>(() => {
    const chat = plan.brief.trim() ? "" : suggestedBrief(project.id);
    return chat ? { text: chat, from: "chat" } : null;
  });
  const [writing, setWriting] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const elapsed = useElapsed(writing);

  async function tidy() {
    setWriting(true);
    setProblem(null);
    try {
      const answer = await tidyStoryboardBrief(project.id, brief);
      setOffer({ text: answer.brief, from: "writer" });
    } catch (err) {
      setProblem(failureOf(err).message);
    } finally {
      setWriting(false);
    }
  }

  function useOffer() {
    if (!offer) return;
    setBrief(offer.text);
    saveBrief(offer.text);
    setOffer(null);
  }

  const [templateUsed, setTemplateUsed] = useState("none");
  const [otherOpen, setOtherOpen] = useState(false);
  const custom = otherLength(plan.filmSeconds);
  // An attached song and the Length disagree (15 s chosen, a 30 s song): offer the song's length.
  const songSeconds = songLength(project.song?.seconds);
  const songDiffers = songSeconds !== null && plan.filmSeconds !== null && Math.abs(plan.filmSeconds - songSeconds) >= 1;
  const showOther = otherOpen || custom !== null;
  const [otherText, setOtherText] = useState(custom !== null ? String(custom) : "");
  useEffect(() => {
    if (custom !== null) setOtherText(String(custom));
  }, [custom]);
  function setLength(seconds: number) {
    setOtherOpen(false);
    if (seconds !== plan.filmSeconds) void story.op("set_plan", { filmSeconds: seconds });
  }
  function commitOther() {
    const value = Math.round(Number(otherText));
    if (!Number.isFinite(value) || value < MIN_FILM_SECONDS || value > MAX_FILM_SECONDS) return;
    if (value !== plan.filmSeconds) void story.op("set_plan", { filmSeconds: value });
  }
  const otherValid = (() => {
    const value = Number(otherText);
    return otherText.trim() === "" || (Number.isFinite(value) && value >= MIN_FILM_SECONDS && value <= MAX_FILM_SECONDS);
  })();

  return (
    <section className="flow-card" aria-labelledby="flow-overview-film">
      <div className="flow-card__head">
        <h3 id="flow-overview-film">{t("flow.overview.film.title", { defaultValue: "Your film" })}</h3>
        <span className="muted-text">{t("flow.overview.film.later", { defaultValue: "Everything here can change later." })}</span>
      </div>

      <label className="control-stack">
        <span className="eyebrow">{t("flow.overview.film.name", { defaultValue: "Name" })}</span>
        <input type="text" className="text-input" value={name} maxLength={200}
          onChange={(event) => setName(event.target.value)} onBlur={saveName}
          onKeyDown={(event) => event.key === "Enter" && (event.target as HTMLInputElement).blur()} />
        {titleAsk || nameFromBrief ? (
          <span className="muted-text" data-testid="title-ask">
            {titleAsk && !titleAsk.on
              ? t("flow.overview.film.titleWanted", { defaultValue: "The brief asks for a title card. Give the film its title here and it goes on the card." })
              : titleAsk
                ? t("flow.overview.film.titleOnCard", { defaultValue: "A title card shows this name. Give the film its title here." })
                : t("flow.overview.film.titleFromBrief", { defaultValue: "The end card shows this name, taken from your brief. Change it here if the film has another title." })}
          </span>
        ) : null}
      </label>
      {nameUnsaved.notice}

      <label className="control-stack">
        <span className="eyebrow">{t("flow.overview.film.brief", { defaultValue: "Brief" })}</span>
        <textarea className="text-area" rows={6} maxLength={4000} value={brief}
          placeholder={t("flow.overview.film.briefPlaceholder", { defaultValue: "What the film is about, how it should feel, who is in it, and how it ends." })}
          onChange={(event) => setBrief(event.target.value)} onBlur={() => saveBrief()} />
      </label>
      {briefUnsaved.notice}
      {brief.trim() ? (
        <div className="flow-overview__actions">
          <button type="button" className="secondary-button" disabled={writing} onClick={() => void tidy()}>
            <Icon name="pen" size={14} />
            {writing
              ? t("flow.overview.film.writing", { defaultValue: "Writing… {seconds} s", seconds: elapsed })
              : t("flow.overview.film.tidy", { defaultValue: "Tidy it up for me" })}
          </button>
          <span className="muted-text">{t("flow.overview.film.tidyNote", { defaultValue: "The writer only changes the brief if you say Use this." })}</span>
        </div>
      ) : null}
      {problem ? <p className="callout error" role="alert">{problem}</p> : null}
      {offer ? (
        <div className="flow-suggestion" role="region" aria-labelledby="flow-overview-offer">
          <span id="flow-overview-offer" className="eyebrow">
            {offer.from === "writer"
              ? t("flow.overview.film.suggests", { defaultValue: "The writer suggests" })
              : t("flow.overview.film.fromChat", { defaultValue: "From your Studio chat" })}
          </span>
          <p>{offer.text}</p>
          <div className="flow-overview__actions">
            <button type="button" className="primary-button" disabled={busy} onClick={useOffer}>
              {t("flow.overview.film.useThis", { defaultValue: "Use this" })}
            </button>
            <button type="button" className="secondary-button" onClick={() => setOffer(null)}>
              {t("flow.overview.film.keepMine", { defaultValue: "Keep mine" })}
            </button>
          </div>
        </div>
      ) : null}

      <div className="flow-overview__row">
        <span id="flow-overview-length" className="eyebrow">{t("flow.overview.film.length", { defaultValue: "Length" })}</span>
        <div className="flow-overview__stack">
          <div className="plan-chips" role="group" aria-labelledby="flow-overview-length">
            {LENGTH_CHOICES.map((seconds) => (
              <button key={seconds} type="button" className={`plan-chip${plan.filmSeconds === seconds && !showOther ? " is-active" : ""}`}
                aria-pressed={plan.filmSeconds === seconds && !showOther} disabled={busy} onClick={() => setLength(seconds)}>
                {lengthText(t, seconds)}
              </button>
            ))}
            <button type="button" className={`plan-chip${showOther ? " is-active" : ""}`} aria-pressed={showOther}
              onClick={() => setOtherOpen(true)}>
              {t("flow.overview.film.other", { defaultValue: "Other" })}
            </button>
            {showOther ? (
              <label className="flow-overview__other">
                <input type="number" className="text-input" min={MIN_FILM_SECONDS} max={MAX_FILM_SECONDS} step={1} value={otherText}
                  aria-invalid={!otherValid}
                  aria-label={t("flow.overview.film.otherLabel", { defaultValue: "Length in seconds, 5 to 600" })}
                  onChange={(event) => setOtherText(event.target.value)} onBlur={commitOther}
                  onKeyDown={(event) => event.key === "Enter" && commitOther()} />
                <span className="muted-text">{t("flow.overview.film.seconds", { defaultValue: "seconds" })}</span>
              </label>
            ) : null}
          </div>
          {!otherValid ? (
            <span className="error-text" role="alert">{t("flow.overview.film.otherRange", { defaultValue: "A film is 5 to 600 seconds long." })}</span>
          ) : null}
          {/* No length chosen and shots written (STUDIO-5): say what the shots run instead of leaving no chip lit. */}
          {plan.filmSeconds === null && project.shots.length > 0 ? (
            <p className="muted-text" data-testid="length-unset">
              {t("flow.overview.film.lengthUnset", { defaultValue: "No length chosen: the shots run {length}.", length: lengthText(t, filmLength(project, null).planned) })}
            </p>
          ) : null}
          {songDiffers && songSeconds !== null ? (
            <p className="plan-brief__song-length muted-text">
              {t("board.plan.length.songDiffers", { defaultValue: "The song runs {length}.", length: lengthText(t, songSeconds) })}{" "}
              <button type="button" className="plan-link" onClick={() => setLength(songSeconds)}>
                {t("board.plan.length.useSong", { defaultValue: "Use the song's length" })}
              </button>
            </p>
          ) : null}
          {/* How many shots a film of this length takes, from the brief or the length (the Shots step writes them); a
              shot list template says its own count instead (B1492). */}
          {templateUsed === "none" ? <PlanSuggestion brief={brief} target={plan.filmSeconds} lengthText={(seconds) => lengthText(t, seconds)} onUseLength={setLength} /> : null}
        </div>
      </div>

      <TemplateRow story={story} project={project} onUsed={setTemplateUsed} />

      <div className="flow-overview__row">
        <span id="flow-overview-size" className="eyebrow">{t("flow.overview.film.size", { defaultValue: "Size" })}</span>
        <SizeRow project={project} ready={ready} busy={busy} labelId="flow-overview-size" onUseSize={onUseSize} />
      </div>
      <div className="flow-overview__format">
        <FormatFields aspect={d.exportPreset} resolution={d.resolution} fps={d.fps} disabled={busy}
          fit={fitContext(videoFit, d.videoModel)} noResolution
          onAspect={(aspect) => onFormat(formatPatch(d, { aspect }))}
          onFps={(fps) => onFormat({ defaults: { fps } })} />
      </div>
    </section>
  );
}
