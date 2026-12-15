/**
 * The Timeline step's Voice card: voice lines are added as today, from the Voice Library or a file, at the playhead
 * (the voice lane's Add audio panel). Lines are spoken in Voice Studio first.
 */
import { useTranslation } from "react-i18next";
import { clock } from "./timelineLogic";

export interface VoiceCardProps {
  playheadS: number;
  disabled: boolean;
  /** The voice lines on the film now. */
  lines: number;
  onAdd: () => void;
}

export function VoiceCard({ playheadS, disabled, lines, onAdd }: VoiceCardProps) {
  const { t } = useTranslation("studio");
  return (
    <section className="flow-timeline__card" aria-labelledby="flow-voice-title">
      <h3 id="flow-voice-title">{t("flow.timeline.voice.title", { defaultValue: "Voice" })}</h3>
      <p className="muted-text">
        {t("flow.timeline.voice.body", { defaultValue: "Add a spoken line from the Voice Library or a file. Make lines in Voice Studio first." })}
      </p>
      <p className="muted-text">
        {t("flow.timeline.voice.count", { defaultValue: "{n, plural, =0 {No voice lines yet.} one {# voice line in the film.} other {# voice lines in the film.}}", n: lines })}
      </p>
      <div className="flow-timeline__actions">
        <button type="button" className="secondary-button" disabled={disabled} onClick={onAdd}>
          {t("flow.timeline.voice.add", { defaultValue: "Add a line at {time}", time: clock(playheadS) })}
        </button>
      </div>
    </section>
  );
}
