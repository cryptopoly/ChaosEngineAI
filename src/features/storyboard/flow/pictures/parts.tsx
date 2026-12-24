/**
 * Small parts the Pictures and Clips steps share (WP5): the time line (a plain figure, marked Measured or Estimated),
 * the references strip, one picture or clip tile that is picked with a click, a tile for a step on its way, the
 * Variations tile (how many, then make them, with the time), the run strip (the running or paused run, with Pause,
 * Resume and Cancel), and the progress line with its meter.
 */
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { ExpandIcon, PlusIcon } from "../../../../components/icons/ActionIcons";
import { formatDuration } from "../../../../components/RunEstimateStrip";
import type { JobProgress, StoryboardTake, VariationCount } from "../../../../types";
import { BatchBar, batchStep, batchTitle } from "../../BatchBar";
import { OffReason } from "../../OffReason";
import { PausedBatchBar, pausedCounts, pausedTitle } from "../../PausedBatchBar";
import { ProjectImage, useProjectFileUrl } from "../../ProjectMedia";
import type { TFn } from "../../qualityText";
import { useRunKeepsBatch } from "../../lead/LeadHold";
import { isBatchRunning, runLostFiles } from "../../storyboardLogic";
import type { UseStoryboardResult } from "../../useStoryboard";
import { motionAllowed } from "../../variations/VariationTile";
import { VARIATION_CHOICES, type MakingSlot, type RefChip, type TimeFigure } from "./makingLogic";
import "./making.css";

export function timeText(t: TFn, figure: TimeFigure | null | undefined): string {
  if (!figure) return t("flow.pictures.time.unknown", { defaultValue: "time not known yet" });
  return t("flow.pictures.time.about", { defaultValue: "about {time}", time: formatDuration(t, figure.seconds) });
}

/** "4 pictures: about 1 min 12 s" with Measured or Estimated beside it. */
export function TimeLine({ what, figure, basis }: { what?: string; figure: TimeFigure | null | undefined; basis?: string | null }) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  return (
    <p className="flow-make__time">
      <span>
        {what ? `${what}: ` : ""}
        <strong>{timeText(tf, figure)}</strong>
      </span>
      {figure ? (
        <span className={`badge ${figure.measured ? "success" : "muted"}`}>
          {figure.measured ? t("flow.pictures.time.measured", { defaultValue: "Measured" }) : t("flow.pictures.time.estimated", { defaultValue: "Estimated" })}
        </span>
      ) : null}
      {basis ? <span className="flow-make__basis muted-text">{basis}</span> : null}
    </p>
  );
}

/** The sentence under a time: where its figure comes from. */
export function basisText(t: TFn, figure: TimeFigure | null | undefined): string | null {
  if (!figure) return null;
  return figure.measured
    ? t("flow.pictures.time.measuredBasis", { defaultValue: "Measured from the takes this project made on this computer." })
    : t("flow.pictures.time.estimatedBasis", { defaultValue: "Worked out from the model's figures, not yet timed on this computer." });
}

export function ProgressLine({ text, done, total, children }: { text: string; done: number; total: number; children?: ReactNode }) {
  const share = total > 0 ? Math.min(100, (done / total) * 100) : 0;
  return (
    <div className="flow-make__progress">
      <strong>{text}</strong>
      <span className="flow-make__meter" aria-hidden="true">
        <span style={{ width: `${share.toFixed(1)}%` }} />
      </span>
      <span className="flow-make__spacer" />
      {children}
    </div>
  );
}

/** The style and the cast a shot's picture uses, each with its picture, or marked when it has none. */
export function RefStrip({ projectId, refs, label }: { projectId: string; refs: RefChip[]; label: string }) {
  const { t } = useTranslation("studio");
  if (refs.length === 0) {
    return <p className="muted-text flow-make__refs-none">{t("flow.pictures.refs.none", { defaultValue: "No style or cast yet: the words alone make the picture." })}</p>;
  }
  return (
    <ul className="flow-make__refs" aria-label={label}>
      {refs.map((ref) => {
        const name = ref.kind === "style" ? (ref.name || t("flow.pictures.refs.style", { defaultValue: "Style" })) : ref.name || t("cast.unnamed", { defaultValue: "Unnamed" });
        return (
          <li key={ref.id} className={`flow-make__ref${ref.image ? "" : " flow-make__ref--words"}`}>
            {ref.image ? <ProjectImage projectId={projectId} rel={ref.image.rel} version={ref.image.hash} className="flow-make__ref-img" thumb={256} /> : <span className="flow-make__ref-img" aria-hidden="true" />}
            <span>{ref.image ? name : t("flow.pictures.refs.wordsOnly", { defaultValue: "{name}: words only, no picture picked", name })}</span>
          </li>
        );
      })}
    </ul>
  );
}

/** `still` is the picture shown until the clip first plays; without one the clip's own first frame is, near the screen. */
function HoverClip({ projectId, take, still, playing }: { projectId: string; take: StoryboardTake; still: string | null; playing: boolean }) {
  const [asked, setAsked] = useState(false);
  if (playing && !asked) setAsked(true);
  const holder = useRef<HTMLSpanElement>(null);
  const url = useProjectFileUrl(projectId, asked || !still ? take.clip : null, take.hashes.clip, still ? {} : { target: holder });
  const picture = useProjectFileUrl(projectId, still, take.hashes.still, { thumb: 256, target: holder });
  const video = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    const node = video.current;
    if (!node) return;
    if (playing) void node.play().catch(() => undefined);
    else {
      node.pause();
      node.currentTime = 0.1;
    }
  }, [playing, url]);
  if (!url && picture) return <img className="flow-tile__media" src={picture} alt="" />;
  if (!url) return <span ref={holder} className="project-media-empty flow-tile__media" aria-hidden="true" />;
  return <video ref={video} className="flow-tile__media" src={`${url}#t=0.1`} poster={picture ?? undefined} muted loop playsInline preload="metadata" aria-hidden="true" />;
}

export interface FlowTileProps {
  projectId: string;
  take: StoryboardTake;
  kind: "picture" | "clip";
  /** A clip: the picture it was made from, shown until the clip first plays. None when the take holds another one now. */
  still?: string | null;
  /** "Picture 2", "Clip 1 · from picture 2". */
  name: string;
  picked: boolean;
  /** Its file is gone (ST-7): the tile says so where it would say In the film. */
  lost?: boolean;
  badges?: ReactNode;
  disabled?: boolean;
  /** Why picking is off (the lead holds the project). */
  disabledTitle?: string;
  onPick: () => void;
  onOpen: () => void;
  /** More buttons in the tile's corner ("Make at full size"). */
  tools?: ReactNode;
  /** The marks ("In the film", the size) on one line under the picture instead of over it (STUDIO-10, the clips). */
  caption?: boolean;
}

export function FileMissing() {
  const { t } = useTranslation("studio");
  return <span className="badge warning">{t("flow.missing.badge", { defaultValue: "File missing" })}</span>;
}

/** A picture or a clip: a click picks it for the film; the corner opens it large. A clip plays muted on hover. */
export function FlowTile({ projectId, take, kind, still = null, name, picked, lost = false, badges, disabled, disabledTitle, onPick, onOpen, tools, caption = false }: FlowTileProps) {
  const { t } = useTranslation("studio");
  const [playing, setPlaying] = useState(false);
  const [gone, setGone] = useState(false); // the picture's own file, also when the film plays the clip made from it
  const play = (on: boolean) => setPlaying(on && kind === "clip" && motionAllowed());
  const marks = (
    <span className={caption ? "flow-tile__caption" : "flow-tile__badges"}>
      {lost || gone ? <FileMissing /> : picked ? <span className="badge accent">{t("flow.pictures.tile.inFilm", { defaultValue: "In the film" })}</span> : null}
      {badges}
    </span>
  );
  const frame = (
    <>
      {kind === "clip" ? <HoverClip projectId={projectId} take={take} still={still} playing={playing} /> : <ProjectImage projectId={projectId} rel={take.still} version={take.hashes.still} className="flow-tile__media" thumb={256} onGone={setGone} />}
      <button
        type="button"
        className="flow-tile__hit"
        aria-pressed={picked}
        aria-label={picked ? t("flow.pictures.tile.picked", { defaultValue: "{name}, in the film", name }) : t("flow.pictures.tile.pick", { defaultValue: "Pick {name}", name })}
        title={disabled ? disabledTitle : undefined}
        disabled={disabled}
        onClick={onPick}
      />
      {caption ? null : marks}
      <span className="flow-tile__label">{name}</span>
      {/* Above the name, never on it (review m1): the name keeps the bottom line, the open button its corner. */}
      {tools ? <span className="flow-tile__extra">{tools}</span> : null}
      <span className="flow-tile__tools">
        <button type="button" className="secondary-button icon-button" aria-label={t("flow.pictures.tile.open", { defaultValue: "Open {name} large", name })}
          title={t("viewer.open", { defaultValue: "Open large" })} onClick={onOpen}>
          <ExpandIcon />
        </button>
      </span>
    </>
  );
  return (
    <div
      className={`flow-tile flow-tile--${kind}${caption ? " flow-tile--captioned" : ""}${picked ? " is-picked" : ""}`}
      data-take-id={take.id}
      onMouseEnter={() => play(true)}
      onMouseLeave={() => play(false)}
      onFocus={() => play(true)}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) play(false);
      }}
    >
      {caption ? (
        <>
          <span className="flow-tile__frame">{frame}</span>
          {marks}
        </>
      ) : frame}
    </div>
  );
}

/** A picture or clip on its way: waiting its turn, being made, or waiting in a paused run (review M3). */
export function MakingTile({ slot, name }: { slot: MakingSlot; name: string }) {
  const { t } = useTranslation("studio");
  return (
    <div className={`flow-tile flow-tile--making flow-tile--${slot.state}`} role="group" aria-label={name}>
      <span className="flow-tile__making">
        {slot.state === "running"
          ? t("flow.pictures.making.now", { defaultValue: "Making…" })
          : slot.state === "paused"
            ? t("flow.pictures.making.paused", { defaultValue: "Waiting: paused" })
            : t("flow.pictures.making.waiting", { defaultValue: "Waiting its turn" })}
      </span>
      <span className="flow-tile__label">{name}</span>
    </div>
  );
}

/** The Variations tile: how many (1, 2 or 4), the button, and what they take. */
export function MoreTile({
  idBase, count, onCount, label, time, disabled, title, why, onMake,
}: {
  idBase: string;
  count: VariationCount;
  onCount: (count: VariationCount) => void;
  label: string;
  time: string;
  disabled?: boolean;
  title?: string;
  /** Why it is off, in a few words on the row (STUDIO-11); the time is left out while it is off. */
  why?: string | null;
  onMake: () => void;
}) {
  const { t } = useTranslation("studio");
  return (
    <div className="flow-tile flow-tile--add">
      <span className="muted-text" id={`${idBase}-label`}>{t("flow.pictures.more.title", { defaultValue: "Variations" })}</span>
      <div className="flow-make__actions">
        <select className="text-input" aria-label={t("flow.pictures.more.howMany", { defaultValue: "How many" })} value={count}
          onChange={(event) => onCount(Number(event.target.value) as VariationCount)}>
          {VARIATION_CHOICES.map((n) => <option key={n} value={n}>{n}</option>)}
        </select>
        <button type="button" data-starts-work="" className="secondary-button" disabled={disabled} title={title} onClick={onMake}
          aria-describedby={disabled && why ? `${idBase}-why` : undefined}>
          <PlusIcon aria-hidden="true" /> {label}
        </button>
      </div>
      {disabled && why ? <OffReason id={`${idBase}-why`} text={why} /> : time && !disabled ? <span className="muted-text">{time}</span> : null}
    </div>
  );
}

/**
 * The running or paused run: where it is, Pause, Resume and Stop; nothing when no run is live. It shows in full only
 * on its own step (`batchStep`: Pictures while it has pictures to make, else Clips); on the other step it is one line
 * that names it and opens its step (review M2), unless a run of this step waits behind it. A paused run is that one
 * line too while "Do the rest" holds the project (ST-3), or stopped and carries it on from its card (ST-24).
 */
export function RunStrip({ story, hold, step, onTab }: { story: UseStoryboardResult; hold: string | null; step?: "pictures" | "clips"; onTab?: (tab: "pictures" | "clips") => void }) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const kept = useRunKeepsBatch();
  const batch = story.batch;
  const live = batch && (isBatchRunning(batch) || (batch.state === "paused" && story.resumeBatch));
  if (!batch || !live) return null;
  const own = batchStep(batch);
  // A run of this step waiting behind it keeps the full bar here: its count and its Cancel are on it.
  const waitingHere = (story.waitingRuns ?? []).some((run) => run && batchStep(run) === step);
  const paused = batch.state === "paused";
  const lost = runLostFiles(batch, story.project?.shots ?? []);
  if ((step && own !== step && !waitingHere) || (paused && (hold !== null || (kept && !lost)))) {
    const { left } = pausedCounts(batch, null);
    const text = paused ? `${pausedTitle(tf, batch)}: ${t("flow.run.toMake", { defaultValue: "{n} to make", n: left })}` : batchTitle(tf, batch);
    const names = { pictures: t("flow.step.pictures", { defaultValue: "Pictures" }), clips: t("flow.step.clips", { defaultValue: "Clips" }) };
    return (
      <p className={`flow-run-link${paused ? " flow-run-link--paused" : ""}`} role="status">
        <span>{text}</span>
        {onTab && own !== step ? (
          <button type="button" className="flow-run-link__go" onClick={() => onTab(own)}>
            {t("flow.export.goTo", { defaultValue: "Go to {step}", step: names[own] })}
          </button>
        ) : null}
      </p>
    );
  }
  if (isBatchRunning(batch)) {
    return (
      <div className="run-bar run-bar--running">
        <BatchBar batch={batch} progress={(story.batchProgress as JobProgress | null) ?? null} onCancel={() => void story.cancelBatch()}
          onPause={story.pauseBatch ? () => void story.pauseBatch?.() : undefined} pausing={story.pausing}
          waiting={story.waitingBatches ?? 0} onCancelWaiting={story.cancelWaiting ? () => void story.cancelWaiting?.() : undefined} />
      </div>
    );
  }
  return (
    <div className="run-bar run-bar--running">
      <PausedBatchBar batch={batch} progress={story.batchProgress ?? null} busy={story.busy} hold={hold} lost={lost}
        onResume={() => void story.resumeBatch?.()} onCancel={() => void story.cancelBatch()} />
    </div>
  );
}
