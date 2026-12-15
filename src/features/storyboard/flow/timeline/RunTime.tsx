/**
 * One time line: what is made, how long it takes, and whether that was measured on this computer or estimated.
 * Every time the Timeline step shows goes through here, so none is shown without saying which it is.
 */
import { useTranslation } from "react-i18next";
import { formatDuration } from "../../../../utils/chatTime";

export interface RunTimeProps {
  /** What is made, for example "2 takes". */
  what: string;
  seconds: number | null;
  basis: "measured" | "estimated";
  /** Runs of this model on this computer the measured time comes from. */
  runs: number;
}

export function RunTime({ what, seconds, basis, runs }: RunTimeProps) {
  const { t, i18n } = useTranslation("studio");
  if (seconds === null) {
    return <p className="flow-timeline__time muted-text">{t("flow.timeline.time.unknown", { defaultValue: "{what}: no time known for this model yet.", what })}</p>;
  }
  const measured = basis === "measured";
  return (
    <p className="flow-timeline__time">
      <span>
        {t("flow.timeline.time.line", { defaultValue: "{what}: about {time}", what, time: formatDuration(seconds, i18n.language) })}
      </span>
      <span className={`badge ${measured ? "success" : "muted"}`}>
        {measured ? t("flow.timeline.time.measured", { defaultValue: "Measured" }) : t("flow.timeline.time.estimated", { defaultValue: "Estimated" })}
      </span>
      <span className="muted-text flow-timeline__time-basis">
        {measured
          ? t("flow.timeline.time.measuredBasis", { defaultValue: "{n, plural, one {From # run of this model on this computer.} other {From # runs of this model on this computer.}}", n: runs })
          : t("flow.timeline.time.estimatedBasis", { defaultValue: "Worked out from the model's figures, not yet timed on this computer." })}
      </span>
    </p>
  );
}
