/**
 * The Sound stage's button while the film still needs its score (`backend_service/storyboard/score.py`): it says what
 * it makes (how long, with which music model), or which music model the film needs when none can run here, and
 * "Make the score" makes it and puts it on the music lane. The request waits for the music; the stage moves on once
 * the project comes back with the track.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { getStoryboardScore, makeStoryboardScore, type StoryboardScoreStatus } from "../../../api/storyboardPlan";
import { failureOf } from "../usePlan";

export interface ScoreActionProps {
  projectId: string;
  revision: number;
  /** A sentence that keeps the button off (the lead holds the project, a batch runs). */
  heldBy: string | null;
  onMade: () => Promise<void> | void;
}

type TFn = (key: string, options: Record<string, unknown>) => string;

/** What Make the score makes, or the music model the film needs when none can run here. */
export function scoreLine(t: TFn, info: StoryboardScoreStatus): string {
  if (info.model) {
    return t("guide.score.with", { defaultValue: "Makes {seconds} s of music from the brief with {model}, on the music lane.", seconds: info.seconds, model: info.model.name });
  }
  if (info.needed) {
    return t("guide.score.needs", { defaultValue: "No music model can run here. The score needs {model}: get it under Music and Audio > Models.", model: info.needed.name });
  }
  return t("guide.score.none", { defaultValue: "No music model can run here: install one under Music and Audio > Models." });
}

export function ScoreAction({ projectId, revision, heldBy, onMade }: ScoreActionProps) {
  const { t } = useTranslation("studio");
  const [info, setInfo] = useState<StoryboardScoreStatus | null>(null);
  const [making, setMaking] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    getStoryboardScore(projectId)
      .then((next) => {
        if (live) setInfo(next);
      })
      .catch(() => {
        if (live) setInfo(null);
      });
    return () => {
      live = false;
    };
  }, [projectId, revision]);

  async function make() {
    setMaking(true);
    setProblem(null);
    try {
      await makeStoryboardScore(projectId);
      await onMade();
    } catch (err) {
      setProblem(failureOf(err).message);
    } finally {
      setMaking(false);
    }
  }

  const line = info ? scoreLine(t, info) : null;
  return (
    <>
      {line ? <p className="muted-text stage-rail__note" role="note">{line}</p> : null}
      {problem ? <p className="stage-rail__note" role="alert">{problem}</p> : null}
      <button
        type="button"
        className="primary-button stage-rail__button"
        disabled={making || !info?.model || heldBy !== null}
        title={heldBy ?? undefined}
        onClick={() => void make()}
      >
        {making ? t("guide.score.making", { defaultValue: "Making the score…" }) : t("guide.action.makeScore", { defaultValue: "Make the score" })}
      </button>
    </>
  );
}
