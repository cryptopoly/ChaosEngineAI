/**
 * The Timeline step's spoken lines (B1489): how many lines the shots have and how many are left, and "Speak the
 * lines", which speaks each line with its speaker's voice (a line with no speaker: the narrator, the film's voice) and
 * places it on the voice lane at its shot. A character who speaks and has no voice gets one first. While it runs the
 * card shows the count and Stop; when no voice is ready here it says so.
 */
import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { PlayIcon } from "../../../components/icons/ActionIcons";
import type { StoryboardProject } from "../../../types";
import { failureOf } from "../usePlan";
import type { UseStoryboardResult } from "../useStoryboard";
import { cancelSpeakJob, getLinesState, getSpeakJob, speakLines, type SpeakJob } from "./voicesApi";
import { allLines, linesLeft } from "./voicesLogic";
import "./voices.css";

const POLL_MS = 1000;
const going = (job: SpeakJob | null) => job?.state === "queued" || job?.state === "running";

export interface SpokenLinesCardProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  disabled: boolean;
}

export function SpokenLinesCard({ story, project, disabled }: SpokenLinesCardProps) {
  const { t } = useTranslation("studio");
  const [job, setJob] = useState<SpeakJob | null>(null);
  const [speech, setSpeech] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const total = allLines(project).length;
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
    if (done.state === "failed") setError(done.error ?? t("flow.lines.failed", { defaultValue: "The lines could not be spoken." }));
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
    } catch (err) {
      setError(failureOf(err).message);
    }
  }

  if (total === 0) return null;
  const busy = going(job);
  return (
    <section className="flow-timeline__card" aria-labelledby="flow-lines-title" data-testid="spoken-lines-card">
      <h3 id="flow-lines-title">{t("flow.lines.card.title", { defaultValue: "Spoken lines" })}</h3>
      <p className="muted-text">
        {t("flow.lines.card.body", { defaultValue: "Each character speaks with their own voice, set on Cast. Lines without a speaker use the film's voice." })}
      </p>
      <p className="muted-text" role="status">
        {busy && job
          ? t("flow.lines.card.speaking", { defaultValue: "Speaking line {done} of {total}…", done: Math.min(job.spoken.length + 1, job.total), total: job.total })
          : left
            ? t("flow.lines.card.left", { defaultValue: "{left, plural, one {# line} other {# lines}} of {total} to speak.", left, total })
            : t("flow.lines.card.done", { defaultValue: "{total, plural, one {The line is spoken.} other {All # lines are spoken.}}", total })}
      </p>
      {speech && left ? <p className="callout warn">{speech}</p> : null}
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
    </section>
  );
}
