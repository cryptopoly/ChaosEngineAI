/**
 * The Timeline step's Voice card (B1489; polish review M2: one card and one name for the voice layer): how many lines the
 * shots have and how many are left, and "Speak the lines", which speaks each line with its speaker's voice (a line with
 * no speaker: the Narrator) and places it on the voice lane at its shot. A character who speaks and has no voice gets
 * one first. While it runs the card shows the count and Stop; when no voice is ready here it says so, with Open Voice
 * Models. Lines that run past their shot or past the film's end (D0257) are said in a warning with Open the shots,
 * never as "All lines are spoken" alone. Under it, a line from the Voice Library or a file is added at the playhead (the voice lane's Add audio panel).
 */
import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { PlayIcon } from "../../../components/icons/ActionIcons";
import { clock } from "../flow/timeline/timelineLogic";
import type { StoryboardProject } from "../../../types";
import type { UseStoryboardResult } from "../useStoryboard";
import { cancelSpeakJob, getLinesState, getSpeakJob, speakLines, type SpeakJob } from "./voicesApi";
import { allLines, linesInClip, linesLeft } from "./voicesLogic";
import { linesLate, linesLateText } from "./linesLate";
import "./voices.css";

const POLL_MS = 1000;
const going = (job: SpeakJob | null) => job?.state === "queued" || job?.state === "running";

export interface SpokenLinesCardProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  disabled: boolean;
  /** The playhead, where a line from the library is added. */
  playheadS: number;
  /** Opens the voice lane's Add audio panel (a line from the Voice Library or a file). */
  onAdd: () => void;
  /** Off while the timeline cannot take a line (the mixer is busy). */
  addDisabled?: boolean;
  /** Opens Voice > Models, where a voice is got. */
  onOpenModels?: () => void;
  /** Opens the Shots step, where lines are shortened (lines that run late). */
  onOpenShots?: () => void;
}

export function SpokenLinesCard({ story, project, disabled, playheadS, onAdd, addDisabled = false, onOpenModels, onOpenShots }: SpokenLinesCardProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as (key: string, options: Record<string, unknown>) => string;
  const late = story.guide?.lines;
  const [job, setJob] = useState<SpeakJob | null>(null);
  const [speech, setSpeech] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const all = allLines(project).length;
  const inClip = linesInClip(project);
  const total = all - inClip; // the lines a voice speaks (D0260: the clip says the others)
  const left = linesLeft(project);

  useEffect(() => {
    let live = true;
    getLinesState(project.id)
      .then((state) => {
        if (!live) return;
        setSpeech(state.speech);
        const running = state.jobs.find((j) => going(j));
        if (running) setJob(running);
      })
      .catch(() => undefined);
    return () => {
      live = false;
    };
  }, [project.id]);

  const finish = useCallback(async (done: SpeakJob) => {
    setJob(done);
    if (done.state === "failed") setError(t("flow.lines.failed", { defaultValue: "The lines could not be spoken." }));
    await story.reload();
  }, [story, t]);

  useEffect(() => {
    if (!job || !going(job)) return;
    const timer = window.setInterval(() => {
      getSpeakJob(project.id, job.id)
        .then((next) => (going(next) ? setJob(next) : void finish(next)))
        .catch(() => undefined);
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [job, project.id, finish]);

  async function start() {
    setError(null);
    try {
      setJob(await speakLines(project.id));
    } catch {
      setError(t("flow.lines.startFailed", { defaultValue: "Speaking the lines could not start. Try again." }));
    }
  }

  const busy = going(job);
  const spokenClips = new Set(allLines(project).map(({ line }) => line.clipId).filter(Boolean));
  const library = project.audio.filter((clip) => clip.kind === "voice" && !spokenClips.has(clip.id)).length;
  return (
    <section className="flow-timeline__card" aria-labelledby="flow-lines-title" data-testid="spoken-lines-card">
      <h3 id="flow-lines-title">{t("flow.lines.card.title", { defaultValue: "Voice" })}</h3>
      {inClip > 0 ? (
        <p className="muted-text" data-testid="lines-in-clip">
          {t("flow.lines.card.inClip", { defaultValue: "{n, plural, one {# line is said} other {# lines are said}} in the clips by the people in the picture, in the voices set on Cast. Their clips' own sound is the dialogue.", n: inClip })}
        </p>
      ) : null}
      {total > 0 ? (
        <>
          <p className="muted-text">
            {t("flow.lines.card.bodyVoice", { defaultValue: "Lines of the Narrator, set on Overview, and of characters off screen are spoken by a voice: each character's own, set on Cast." })}
          </p>
          <p className="muted-text" role="status">
            {busy && job
              ? t("flow.lines.card.speaking", { defaultValue: "Speaking line {done} of {total}…", done: Math.min(job.spoken.length + 1, job.total), total: job.total })
              : left === total
                ? t("flow.lines.card.allLeft", { defaultValue: "{left, plural, one {# line} other {# lines}} to speak.", left })
                : left
                  ? t("flow.lines.card.left", { defaultValue: "{left} of {total} lines still to speak.", left, total })
                  : t("flow.lines.card.done", { defaultValue: "{total, plural, one {The line is spoken.} other {All # lines are spoken.}}", total })}
          </p>
          {speech && left ? (
            <div className="callout warning" role="note">
              <p>{t("flow.lines.card.noVoice", { defaultValue: "No voice is ready to speak the lines. Get one under Voice > Models." })}</p>
              {onOpenModels ? (
                <button type="button" className="secondary-button" onClick={onOpenModels}>
                  {t("flow.overview.models.openVoice", { defaultValue: "Open Voice Models" })}
                </button>
              ) : null}
            </div>
          ) : null}
          {!busy && late && linesLate(late) ? (
            <div className="callout warning" role="note" data-testid="lines-late">
              <p>{linesLateText(tf, late)}</p>
              {onOpenShots ? (
                <button type="button" className="secondary-button" onClick={onOpenShots}>
                  {t("flow.timeline.openShots", { defaultValue: "Open the shots" })}
                </button>
              ) : null}
            </div>
          ) : null}
          {error ? <p className="callout error" role="alert">{error}</p> : null}
          {job?.state === "done" && job.notes.length ? <p className="callout">{job.notes.join(" ")}</p> : null}
          <div className="flow-timeline__actions">
            {busy && job ? (
              <button type="button" className="secondary-button" onClick={() => void cancelSpeakJob(project.id, job.id)}>
                {t("flow.lines.card.stop", { defaultValue: "Stop" })}
              </button>
            ) : (
              <button type="button" className="secondary-button" disabled={disabled || left === 0 || Boolean(speech)} onClick={() => void start()}>
                <PlayIcon aria-hidden="true" />
                {t("flow.lines.card.speak", { defaultValue: "Speak the lines" })}
              </button>
            )}
          </div>
        </>
      ) : inClip > 0 ? null : (
        <p className="muted-text">
          {t("flow.lines.card.noLines", { defaultValue: "No shot has a spoken line yet. Write lines on Shots, or add one from the Voice Library." })}
        </p>
      )}
      <div className="flow-lines__library">
        <p className="muted-text">
          {t("flow.timeline.voice.count", { defaultValue: "{n, plural, =0 {No line from the Voice Library yet.} one {# line from the Voice Library in the film.} other {# lines from the Voice Library in the film.}}", n: library })}
        </p>
        <div className="flow-timeline__actions">
          <button type="button" className="secondary-button" disabled={addDisabled} onClick={onAdd}>
            {t("flow.timeline.voice.add", { defaultValue: "Add a line at {time}", time: clock(playheadS) })}
          </button>
        </div>
      </div>
    </section>
  );
}
