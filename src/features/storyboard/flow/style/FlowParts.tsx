/**
 * The small parts the Style and Cast steps share (WP3): the writer's dashed button, the How many chips, the time
 * line, a callout, and the candidate tiles (pick one; a running job's pictures show as "Making..." until they land;
 * each opens large; a picture in use that is no candidate, such as a shot still used as the reference, comes first).
 */
import { useState, type CSSProperties, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardCandidate, StoryboardCandidateEstimate, StoryboardRefImage, WaitingModel } from "../../../../types";
import { MediaViewer } from "../../MediaViewer";
import { noModelText, WaitingModelTime } from "../../WaitingModelHelp";
import { ProjectImage } from "../../ProjectMedia";
import { ClockIcon, ExpandIcon, InfoIcon, PenIcon, WarnIcon } from "./FlowIcons";
import { COUNTS, isOwn, timeFacts } from "./flowRefsLogic";
// The tile's own rules are the Pictures step's (FE-2).
import "../pictures/making.css";
import "./flowRefs.css";
import { WriterPick } from "../rest/DoTheRest";

export function WriterButton({ label, busy, disabled, off, onClick }: {
  label: string;
  busy: boolean;
  disabled?: boolean;
  /** Why the writer cannot write (no chat model): the button is off and says so on hover. */
  off?: string | null;
  onClick: () => void;
}) {
  const { t } = useTranslation("studio");
  return (
    <button type="button" data-starts-work="" className={`flow-writer-button${busy ? " is-writing" : ""}`} disabled={busy || disabled || Boolean(off)}
      title={off ?? undefined} onClick={onClick} aria-busy={busy}>
      <PenIcon />
      {busy ? t("flow.style.writing", { defaultValue: "Writing…" }) : label}
    </button>
  );
}

export function CountChips({ value, onChange, label, disabled }: { value: number; onChange: (n: number) => void; label: string; disabled?: boolean }) {
  return (
    <div className="flow-chips" role="radiogroup" aria-label={label}>
      {COUNTS.map((n) => (
        <button
          key={n}
          type="button"
          role="radio"
          aria-checked={n === value}
          className={`flow-chip${n === value ? " is-active" : ""}`}
          disabled={disabled}
          onClick={() => onChange(n)}
        >
          {n}
        </button>
      ))}
    </div>
  );
}

export function TimeLine({ reasonId, estimate, count, model, missing, waiting, brief, onOpenAppTab }: {
  /** The id of the reason said instead of a time: the Make button, which is off, points at it. */
  reasonId?: string;
  estimate: StoryboardCandidateEstimate | null | undefined;
  count: number;
  model?: string | null;
  /** Not empty when no picture model can run: said instead of a time. */
  missing?: string[];
  /** The picture model on the disk that is not used, when that is why none can run. */
  waiting?: WaitingModel | null;
  /** Another card on the step gives the reason in full. */
  brief?: boolean;
  onOpenAppTab?: Parameters<typeof WaitingModelTime>[0]["onOpenAppTab"];
}) {
  const { t } = useTranslation("studio");
  const facts = timeFacts(estimate);
  if (waiting) return <Callout tone="warn"><WaitingModelTime id={reasonId} model={waiting} brief={brief} onOpenAppTab={onOpenAppTab} /></Callout>;
  if (missing && missing.length > 0) return <Callout tone="warn"><span id={reasonId}>{noModelText("image")}</span></Callout>;
  return (
    <p className="flow-time-line">
      <ClockIcon />
      <span>
        {facts
          ? facts.measured
            ? t("flow.style.timeMeasured", { defaultValue: "About {time} for {count} pictures, timed from this film's earlier pictures", time: facts.time, count })
            : t("flow.style.timeEstimated", { defaultValue: "About {time} for {count} pictures, estimated", time: facts.time, count })
          : t("flow.style.timeUnknown", { defaultValue: "{count} pictures; no time known for this model yet", count })}
        {model ? <span className="muted-text"> · {model}</span> : null}
      </span>
    </p>
  );
}

export function Callout({ tone = "info", children }: { tone?: "info" | "warn" | "error"; children: ReactNode }) {
  return (
    <div className={`flow-callout flow-callout--${tone}`} role={tone === "error" ? "alert" : undefined}>
      {tone === "info" ? <InfoIcon /> : <WarnIcon />}
      <span>{children}</span>
    </div>
  );
}

export interface CandidateTilesProps {
  projectId: string;
  candidates: StoryboardCandidate[];
  picked: string | null;
  /** Pictures a running job has still to make. */
  pending: number;
  /** "Picture 3" or "Elara 3". */
  label: (index: number) => string;
  /** The reference's first picture when it is no candidate (a shot still or an older picture): shown first, in use. */
  inUse?: StoryboardRefImage | null;
  portrait?: boolean;
  /** The film's shape for landscape tiles, "16 / 9". */
  aspect?: string;
  disabled?: boolean;
  /** The candidates "Do the rest for me" picked (`flow.writerPicks`): the picked one is marked "Writer's pick". */
  writerPicks?: string[];
  onPick: (candidateId: string | null) => void;
}

export function CandidateTiles({ projectId, candidates, picked, pending, label, inUse, portrait, aspect, disabled, writerPicks, onPick }: CandidateTilesProps) {
  const { t } = useTranslation("studio");
  const [viewing, setViewing] = useState<number | null>(null);
  const shape = aspect && !portrait ? ({ "--flow-ratio": aspect } as CSSProperties) : undefined;
  const inUseName = t("flow.style.inUse", { defaultValue: "In the film" });
  const shown = [
    ...(inUse ? [{ rel: inUse.path, version: inUse.hash, label: inUseName }] : []),
    ...candidates.map((candidate, index) => ({ rel: candidate.path, version: candidate.hash, label: label(index) })),
  ];
  const offset = inUse ? 1 : 0;
  const open = (index: number, name: string) => (
    <button
      type="button"
      className="flow-tile__open"
      aria-label={t("flow.style.openLarge", { defaultValue: "Open {name} large", name })}
      title={t("flow.style.openLarge", { defaultValue: "Open {name} large", name })}
      onClick={() => setViewing(index)}
    >
      <ExpandIcon />
    </button>
  );
  return (
    <div className={`flow-tiles${portrait ? " flow-tiles--portrait" : ""}`} style={shape}>
      {inUse ? (
        <div className="flow-tile is-picked" data-in-use="true">
          <ProjectImage projectId={projectId} rel={inUse.path} version={inUse.hash} className="flow-tile__img" thumb={512} />
          <span className="flow-tile__badges">
            <span className="flow-badge flow-badge--accent">{inUseName}</span>
          </span>
          {open(0, inUseName)}
        </div>
      ) : null}
      {candidates.map((candidate, index) => {
        const isPicked = candidate.id === picked;
        const name = label(index);
        return (
          <div key={candidate.id} className={`flow-tile${isPicked ? " is-picked" : ""}`} data-candidate={candidate.id}>
            <ProjectImage projectId={projectId} rel={candidate.path} version={candidate.hash} className="flow-tile__img" thumb={512} />
            <button
              type="button"
              className="flow-tile__hit"
              aria-pressed={isPicked}
              aria-label={isPicked ? t("flow.style.tilePicked", { defaultValue: "{name}, picked", name }) : name}
              title={isPicked ? t("flow.style.unpickTitle", { defaultValue: "Click again to un-pick" }) : t("flow.style.pickTitle", { defaultValue: "Pick this one" })}
              disabled={disabled}
              onClick={() => onPick(isPicked ? null : candidate.id)}
            />
            <span className="flow-tile__badges">
              {isPicked ? <span className="flow-badge flow-badge--accent">{t("flow.style.picked", { defaultValue: "Picked" })}</span> : null}
              {isPicked && writerPicks?.includes(candidate.id) ? <WriterPick /> : null}
              {isOwn(candidate) ? <span className="flow-badge">{t("flow.style.yours", { defaultValue: "Yours" })}</span> : null}
            </span>
            {open(index + offset, name)}
            <span className="flow-tile__label">{name}</span>
          </div>
        );
      })}
      {Array.from({ length: pending }, (_, i) => (
        <div key={`pending-${i}`} className="flow-tile flow-tile--making" aria-label={t("flow.style.making", { defaultValue: "Making…" })}>
          <span className="flow-tile__making">{t("flow.style.making", { defaultValue: "Making…" })}</span>
        </div>
      ))}
      {viewing !== null && shown[viewing] ? (
        <MediaViewer
          projectId={projectId}
          items={shown.map((item) => ({ ...item, kind: "still" as const }))}
          start={viewing}
          onClose={() => setViewing(null)}
        />
      ) : null}
    </div>
  );
}
