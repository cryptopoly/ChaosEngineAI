/**
 * The Shots step's length card: the shots' total against the film's length, a bar with one segment per shot and a
 * mark at the asked length, and "Spread N s over the shots" (or "Take N s off the shots") that sets every length in one
 * Undo (`set_lengths`) within the longest shot this computer renders at the film's size. Redo all shots and Add a shot
 * sit beside the total.
 */
import { useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardShot } from "../../../../types";
import type { UseStoryboardResult } from "../../useStoryboard";
import { lengthState, MIN_SHOT_SECONDS, noWordsYet, spreadLengths } from "./shotsLogic";

export interface LengthCardProps {
  story: UseStoryboardResult;
  shots: StoryboardShot[];
  /** The film's length, or null (no length asked, or a film cut to a song). */
  target: number | null;
  cap: number;
  /** Redo all shots and Add a shot, drawn beside the total. */
  actions: ReactNode;
  /** The film's planned length, for a film cut to its song: the shots' own seconds overlap there. */
  songFilm?: number | null;
  /** The film's made length (the timeline over the made clips), when it differs from the shots' total (STUDIO-5). */
  made?: number | null;
}

export function LengthCard({ story, shots, target, cap, actions, songFilm = null, made = null }: LengthCardProps) {
  const { t } = useTranslation("studio");
  const [note, setNote] = useState<string | null>(null);
  const state = lengthState(shots, target);
  const scale = Math.max(state.total, target ?? 0, 1);
  const amount = Math.abs(state.diff);
  // What Spread would do (m8): nothing to move hides the button and says why; shots with a clip that would change
  // length are named before they are stretched.
  const plan = target && state.verdict !== "none" && state.verdict !== "match" ? spreadLengths(shots, target, cap) : null;
  const moves = plan ? Object.keys(plan.seconds) : [];
  const withClip = shots.filter((shot) => moves.includes(shot.id) && shot.takes.some((take) => take.id === shot.activeTake && take.clip)).length;
  const stuck = plan !== null && moves.length === 0;

  async function spread() {
    if (!target) return;
    const { seconds, left } = spreadLengths(shots, target, cap);
    setNote(null);
    if (Object.keys(seconds).length > 0 && !(await story.op("set_lengths", { seconds }))) return;
    if (left >= 0.05) {
      setNote(t("flow.shots.length.stillShort", {
        defaultValue: "Every shot is at its longest ({cap} s), and {n} s are still missing. Add a shot or extend one.",
        cap,
        n: Math.round(left * 10) / 10,
      }));
    } else if (left <= -0.05) {
      setNote(t("flow.shots.length.stillLong", {
        defaultValue: "Every shot is at {min} s. Remove a shot to make the film shorter.",
        min: MIN_SHOT_SECONDS,
      }));
    }
  }

  return (
    <section className="flow-shots__card" aria-label={t("flow.shots.length.label", { defaultValue: "Length" })}>
      <div className="flow-len__status" role="status">
        {state.verdict === "none" ? (
          <strong>{t("flow.shots.length.total", { defaultValue: "{n, plural, one {# shot} other {# shots}}, {seconds} s", n: shots.length, seconds: songFilm ?? state.total })}</strong>
        ) : state.verdict === "match" ? (
          <>
            <strong>{t("flow.shots.length.seconds", { defaultValue: "{n} s", n: state.total })}</strong>
            <span className="muted-text">{t("flow.shots.length.asAsked", { defaultValue: "as asked." })}</span>
          </>
        ) : (
          <>
            <strong className="is-off">{t("flow.shots.length.of", { defaultValue: "{total} s of {target} s", total: state.total, target })}</strong>
            <span>
              {state.verdict === "short"
                ? t("flow.shots.length.short", { defaultValue: "{n} s short.", n: amount })
                : t("flow.shots.length.long", { defaultValue: "{n} s too long.", n: amount })}
            </span>
            {stuck ? null : (
              <button type="button" className="secondary-button small-button" disabled={story.busy} onClick={() => void spread()}>
                {state.verdict === "short"
                  ? t("flow.shots.length.spread", { defaultValue: "Spread {n} s over the shots", n: amount })
                  : t("flow.shots.length.takeOff", { defaultValue: "Take {n} s off the shots", n: amount })}
              </button>
            )}
          </>
        )}
        {made !== null ? (
          <span className="muted-text" data-testid="length-made">
            {t("flow.shots.length.made", { defaultValue: "({n} s made)", n: made })}
          </span>
        ) : null}
        <span className="flow-len__spacer" />
        {actions}
      </div>
      <div className="flow-len__bar" aria-hidden="true">
        {shots.map((shot, index) => (
          <span key={shot.id} className={`flow-len__seg${noWordsYet(shot) ? " is-blank" : ""}`}
            style={{ width: `${((shot.seconds / scale) * 100).toFixed(3)}%` }}
            title={t("flow.shots.length.segment", { defaultValue: "Shot {n}: {seconds} s", n: index + 1, seconds: shot.seconds })}>
            {shot.seconds / scale >= 0.04 ? index + 1 : ""}
          </span>
        ))}
        {target ? <span className="flow-len__target" style={{ left: `calc(${((target / scale) * 100).toFixed(3)}% - 1px)` }} /> : null}
      </div>
      {note ? <p className="muted-text" role="status">{note}</p> : stuck ? (
        <p className="muted-text">
          {state.verdict === "short"
            ? t("flow.shots.length.stuckShort", { defaultValue: "Every shot is at its longest ({cap} s). Add a shot or extend one to make the film longer.", cap })
            : t("flow.shots.length.stillLong", { defaultValue: "Every shot is at {min} s. Remove a shot to make the film shorter.", min: MIN_SHOT_SECONDS })}
        </p>
      ) : withClip > 0 ? (
        <p className="muted-text">
          {t("flow.shots.length.clipsChange", {
            defaultValue: "{n, plural, one {Spreading changes the length of # shot that has a clip: make its clip again afterwards.} other {Spreading changes the length of # shots that have a clip: make their clips again afterwards.}}",
            n: withClip,
          })}
        </p>
      ) : null}
    </section>
  );
}
