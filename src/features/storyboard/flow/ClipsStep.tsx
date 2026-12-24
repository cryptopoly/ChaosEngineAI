/**
 * Step 6, Clips (WP5): one row per shot. Make a clip from the shot's picked picture, make 1, 2 or 4 more (Variations),
 * and pick one for the film. Each shot is made at Draft size (the clip model's quick size, to check the motion) or Full
 * size (the film's size), switched per shot or for every shot (`set_clip_size`); a draft clip has "Make at full size".
 * Shots whose clip does not fit this computer's memory at their size are named, with "Shorten to N s". The Drafts and
 * Final steps are gone: an old project's kept shots were given Full size by the schema 4 migration.
 */
import { useContext, useRef, useState, type CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardTooLong } from "../../../api/storyboard";
import type { StoryboardShot, VariationCount } from "../../../types";
import { useLeadHold } from "../lead/LeadHold";
import { FailureNote } from "../FailureNote";
import { LipSyncGapContext, LipSyncGapNote } from "../LipSyncGap";
import type { TFn } from "../qualityText";
import { isBatchRunning, modelsMissingReason, runLostFiles } from "../storyboardLogic";
import { ClipRow } from "./clips/ClipRow";
import { SizeSwitch } from "./clips/SizeSwitch";
import { draftClipSize } from "./overview/overviewLogic";
import {
  allSize,
  bySize,
  canMakeClip,
  hasClipInFilm,
  makesPicture,
  makingSlots,
  missingClipIds,
  perShotClip,
  pickedPicture,
  shotSize,
  smallClipIds,
  sumTimes,
  type ClipChoice,
  type SizeKind,
  type TimeFigure,
} from "./pictures/makingLogic";
import { basisText, ProgressLine, RunStrip, TimeLine } from "./pictures/parts";
import { ShotOverlays, useShotRequests, type Overlay } from "./pictures/ShotOverlays";
import { useFlowEstimates } from "./pictures/useFlowEstimates";
import { useLostPictures } from "./pictures/useLostPictures";
import type { FlowStepProps } from "./stepProps";
import { StepModelNote } from "../WaitingModelHelp";

/** The shots of a "does not fit" answer that are set to this size, by number, and the longest length that fits. */
export function tooLongAt(tooLong: StoryboardTooLong | null | undefined, shots: readonly StoryboardShot[], size: SizeKind) {
  if (!tooLong) return null;
  const ids = tooLong.shotIds.filter((id) => {
    const shot = shots.find((s) => s.id === id);
    return shot && shotSize(shot) === size;
  });
  if (ids.length === 0) return null;
  const numbers = ids.map((id) => shots.findIndex((s) => s.id === id) + 1);
  return { ids, numbers, longest: tooLong.longest, width: tooLong.width, height: tooLong.height };
}

export function ClipsStep({ story, project, guide, deps, focus, onTab, onOpenShot }: FlowStepProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const hold = useLeadHold();
  const list = useRef<HTMLDivElement>(null);
  const [overlay, setOverlay] = useState<Overlay | null>(null);
  const [counts, setCounts] = useState<Record<string, VariationCount>>({});
  const [notices, setNotices] = useState<Record<string, string>>({});
  useShotRequests(focus, list, setOverlay);

  const shots = project.shots;
  const quality = guide?.quality ?? null;
  const gone = useLostPictures(project);
  const able = shots.filter((s) => canMakeClip(s, gone));
  const ids = able.map((s) => s.id);
  const clipModel = project.defaults.videoModel;
  // Two requests price a clip of every shot at each size; each shot's share goes by its length. While no shot can make
  // a clip yet, one over every shot, as Overview's, tells the draft size of the model Automatic uses.
  const estimates = useFlowEstimates(project.id, project.revision, {
    draft: ids.length > 0 ? { what: "more-clips", shotIds: ids, count: 1, draft: true } : null,
    full: ids.length > 0 ? { what: "more-clips", shotIds: ids, count: 1, draft: false } : null,
    size: ids.length === 0 && !clipModel ? { what: "clip", shotIds: shots.map((s) => s.id), draft: true } : null,
  });
  const perDraft = perShotClip(estimates.draft, able);
  const perFull = perShotClip(estimates.full, able);
  const own = (shot: StoryboardShot): TimeFigure | null => (shotSize(shot) === "draft" ? perDraft : perFull).get(shot.id) ?? null;
  // The film's clips model cannot lip-sync the vocals of these: Make leaves them out until it can.
  const gap = useContext(LipSyncGapContext)?.gap;
  const unsung = new Set(gap?.shotIds);
  const missing = missingClipIds(shots, gone).filter((id) => !unsung.has(id));
  const groups = bySize(shots, missing);
  const missingTime = sumTimes(missing.map((id) => own(shots.find((s) => s.id === id)!)));
  const small = smallClipIds(shots, quality).filter((id) => !unsung.has(id) && shots.some((s) => s.id === id && !s.locked && s.startFrom !== "upload"));
  const smallTime = sumTimes(small.map((id) => perFull.get(id)));
  const inFilm = shots.filter(hasClipInFilm).length;
  const noPicture = shots.filter((s) => makesPicture(s) && !pickedPicture(s, gone)).length;
  // A paused run whose shots lost their files only waits to be cleared: nothing is on its way, and Make is free.
  const batch = runLostFiles(story.batch, shots) ? null : story.batch;
  const runs = [batch, ...(story.waitingRuns ?? [])];
  // A live run has the one clock: its bar's time left. The card and the rows show none while it is (review M3).
  // Its bar carries it on too (Resume): a second Make beside it would make the same clips twice (ST-5).
  const clockInBar = isBatchRunning(batch) || batch?.state === "paused";
  const target = quality?.target;
  const draftSize = draftClipSize(estimates.draft ?? estimates.size ?? null, quality, clipModel);
  const shape = (target ? { "--flow-ratio": `${target.width} / ${target.height}` } : {}) as CSSProperties;
  const overFull = tooLongAt(estimates.full?.tooLong, shots, "full");
  const overDraft = tooLongAt(estimates.draft?.tooLong, shots, "draft");
  const model = estimates.draft?.videoModel ?? estimates.full?.videoModel ?? null;
  const noModel = modelsMissingReason(estimates.draft ?? estimates.full);
  const off = hold ?? noModel;
  const gapIsWhy = Boolean(noModel && gap?.pick);  // the note names the clip model to get
  // Shots without a clip in the film that Make leaves out because they are locked.
  const lockedOut = shots.filter((s) => s.locked && !hasClipInFilm(s) && s.startFrom !== "upload" && (!makesPicture(s) || pickedPicture(s, gone))).length;

  async function makeMissing() {
    // One run per size; the second waits its turn behind the first.
    if (groups.draft.length > 0) await story.startBatch("clip", groups.draft, false, true);
    if (groups.full.length > 0) await story.startBatch("clip", groups.full, false, false);
  }

  async function pick(shot: StoryboardShot, clip: ClipChoice) {
    if (clip.picked) return;
    const ok = await story.op("pick_take", { shotId: shot.id, takeId: clip.take.id });
    if (!ok) return;
    const name = clip.picture > 0
      ? t("flow.clips.tile.nameFrom", { defaultValue: "Clip {n} · from picture {picture}", n: clip.number, picture: clip.picture })
      : t("flow.clips.tile.name", { defaultValue: "Clip {n}", n: clip.number });
    setNotices((current) => ({
      ...current,
      [shot.id]: clip.fromPicked || clip.picture === 0
        ? t("flow.clips.picked.plain", { defaultValue: "{name} is in the film.", name })
        : t("flow.clips.picked.withPicture", { defaultValue: "{name} is in the film, and picture {picture} with it.", name, picture: clip.picture }),
    }));
  }

  function shorten(over: { ids: string[]; longest: number | null }) {
    if (over.longest == null) return;
    const seconds = Object.fromEntries(over.ids.filter((id) => shots.some((s) => s.id === id && !s.locked)).map((id) => [id, over.longest as number]));
    if (Object.keys(seconds).length > 0) void story.op("set_lengths", { seconds });
  }

  if (shots.length === 0) {
    return (
      <div className="flow-make">
        <div className="flow-make__empty">
          <p>{t("flow.clips.noShots", { defaultValue: "No shots yet. Write them first." })}</p>
          <button type="button" className="primary-button" onClick={() => onTab("shots")}>{t("flow.clips.goShots", { defaultValue: "Go to Shots" })}</button>
        </div>
      </div>
    );
  }

  const tooLongNote = (over: NonNullable<ReturnType<typeof tooLongAt>>, size: SizeKind) => (
    <div className="callout warning flow-make__notice" role="note" key={size}>
      <span>
        {over.longest != null
          ? t("flow.clips.tooLong.some", {
              defaultValue: "{n, plural, one {Shot {shots} does not fit this computer's memory at {width} × {height}.} other {Shots {shots} do not fit this computer's memory at {width} × {height}.}} The longest clip that fits is {longest} s.",
              n: over.numbers.length, shots: over.numbers.join(", "), width: over.width, height: over.height, longest: over.longest,
            })
          : t("flow.clips.tooLong.none", {
              defaultValue: "{n, plural, one {Shot {shots} does not fit this computer's memory at {width} × {height}, at any length.} other {Shots {shots} do not fit this computer's memory at {width} × {height}, at any length.}}",
              n: over.numbers.length, shots: over.numbers.join(", "), width: over.width, height: over.height,
            })}
        {size === "full" ? ` ${t("flow.clips.tooLong.orDraft", { defaultValue: "Or make them at Draft size." })}` : ""}
      </span>
      {over.longest != null ? (
        <button type="button" className="secondary-button" disabled={story.busy || hold !== null} title={hold ?? undefined} onClick={() => shorten(over)}>
          {t("flow.clips.tooLong.shorten", { defaultValue: "Shorten to {longest} s", longest: over.longest })}
        </button>
      ) : null}
    </div>
  );

  const makeAll = t("flow.clips.makeMissing", { defaultValue: "{n, plural, one {Make a clip for the # shot without one} other {Make a clip for the # shots without one}}", n: missing.length });
  // All made: the heading and its bar say so already (STUDIO-9); only locked shots left out need a word.
  const nothing = lockedOut > 0
    ? t("flow.clips.lockedOut", { defaultValue: "{n, plural, one {# shot without a clip is locked.} other {# shots without a clip are locked.}}", n: lockedOut })
    : null;
  const seconds = missing.reduce((sum, id) => sum + (shots.find((s) => s.id === id)?.seconds ?? 0), 0);

  return (
    <div className="flow-make" style={shape} ref={list}>
      <RunStrip story={story} hold={hold} step="clips" onTab={onTab} />
      <section className="flow-make__card" aria-label={t("flow.clips.title", { defaultValue: "Clips" })}>
        <ProgressLine text={t("flow.clips.progress", { defaultValue: "{n} of {total} shots have a clip in the film.", n: inFilm, total: shots.length })} done={inFilm} total={shots.length}>
          <span className="flow-make__eyebrow" id="flow-clips-all-size">{t("flow.clips.size.all", { defaultValue: "New clips, every shot" })}</span>
          <SizeSwitch value={allSize(shots)} label={t("flow.clips.size.all", { defaultValue: "New clips, every shot" })} disabled={story.busy || hold !== null}
            title={hold ?? undefined} onChange={(size) => void story.op("set_clip_size", { size, shotIds: null })} />
        </ProgressLine>
        {target && draftSize ? (
          <p className="muted-text">
            {t("flow.clips.sizes", {
              defaultValue: "Draft, {dw} × {dh}: quick, to check the motion. Full size, {fw} × {fh}: for the film. Switch one shot below, or all of them here.",
              dw: draftSize.width, dh: draftSize.height, fw: target.width, fh: target.height,
            })}
          </p>
        ) : null}
        <div className="flow-make__actions">
          {missing.length > 0 ? (clockInBar ? null : (
            <button type="button" data-starts-work="" className="primary-button" disabled={off !== null || story.busy} title={off ?? undefined}
              aria-describedby={noModel ? "flow-clips-no-model" : undefined} onClick={() => void makeMissing()}>
              {makeAll}
            </button>
          )) : nothing ? <span className="muted-text">{nothing}</span> : null}
          {noPicture > 0 ? (
            <>
              <span className="muted-text">{t("flow.clips.noPicture", { defaultValue: "{n, plural, one {# shot has no picked picture yet.} other {# shots have no picked picture yet.}}", n: noPicture })}</span>
              <button type="button" className="secondary-button" onClick={() => onTab("pictures")}>{t("flow.clips.goPictures", { defaultValue: "Go to Pictures" })}</button>
            </>
          ) : null}
        </div>
        {/* A size that does not fit is said below, with the length that does. */}
        {gapIsWhy ? null : <StepModelNote id="flow-clips-no-model" estimate={overFull || overDraft ? null : estimates.draft ?? estimates.full} kind="video" reason={noModel} onOpenAppTab={deps.onOpenAppTab} runAnyway={story.runAnyway} />}
        <LipSyncGapNote id={gapIsWhy ? "flow-clips-no-model" : undefined} />
        {missing.length > 0 && !clockInBar ? (
          <TimeLine figure={missingTime} basis={basisText(tf, missingTime)}
            what={model
              ? t("flow.clips.timeWhatModel", { defaultValue: "{seconds} s of clips with {model}", seconds: Math.round(seconds * 10) / 10, model })
              : t("flow.clips.timeWhat", { defaultValue: "{seconds} s of clips", seconds: Math.round(seconds * 10) / 10 })} />
        ) : null}
        {small.length > 0 ? (
          <div className="flow-make__notice">
            <span>{t("flow.clips.small", { defaultValue: "{n, plural, one {# shot is set to full size and has a draft in the film.} other {# shots are set to full size and have a draft in the film.}}", n: small.length })}</span>
            {clockInBar ? null : (
              <>
                <button type="button" className="secondary-button" disabled={off !== null || story.busy} title={off ?? undefined} onClick={() => void story.startBatch("clip", small, false, false)}>
                  {t("flow.clips.makeSmallFull", { defaultValue: "{n, plural, one {Make it at full size} other {Make them at full size}}", n: small.length })}
                </button>
                <TimeLine figure={smallTime} />
              </>
            )}
          </div>
        ) : null}
        {overFull ? tooLongNote(overFull, "full") : null}
        {overDraft ? tooLongNote(overDraft, "draft") : null}
      </section>
      {shots.map((shot, index) => {
        const failure = guide?.failures?.find((f) => f.shotId === shot.id && f.kind === "clip") ?? null;
        const notice = notices[shot.id];
        const size = shotSize(shot);
        const source = pickedPicture(shot, gone);
        return (
          <ClipRow key={shot.id} project={project} shot={shot} number={index + 1} quality={quality}
            slots={makingSlots(runs, shot, "clip")}
            failure={failure ? <FailureNote failure={failure} story={story} project={project} shot={shot} estimate={estimates.draft ?? estimates.full} noModel={noModel !== null}
              off={off ?? (canMakeClip(shot, gone) ? null : t("flow.clips.row.noPicture", { defaultValue: "No picked picture yet." }))} onOpenAppTab={deps.onOpenAppTab} onWords={() => onOpenShot(shot.id, "words")} /> : null}
            count={counts[shot.id] ?? 2} onCount={(n) => setCounts((c) => ({ ...c, [shot.id]: n }))}
            makeOff={off ?? (unsung.has(shot.id) ? t("lipSyncModel.row", { defaultValue: "The film's clip model cannot lip-sync this shot's vocal." }) : null)}
            perClip={own(shot)} perFullClip={perFull.get(shot.id) ?? null} hold={hold} busy={story.busy} noClock={clockInBar} pictureLost={gone.has(shot.id)}
            notice={notice ? <p className="muted-text" role="status">{notice}</p> : null}
            onSize={(next) => void story.op("set_clip_size", { size: next, shotIds: [shot.id] })}
            onPick={(clip) => void pick(shot, clip)}
            onMore={() => void story.startBatch("more-clips", [shot.id], false, size === "draft", {
              count: counts[shot.id] ?? 2, ...(makesPicture(shot) && source ? { takeId: source.id } : {}),
            })}
            onFull={(clip) => void (clip.picked
              ? story.startBatch("clip", [shot.id], false, false)
              : story.startBatch("more-clips", [shot.id], false, false, { count: 1, takeId: clip.take.id }))}
            onRetry={() => void story.startBatch("clip", [shot.id], false, size === "draft")}
            onOpen={(takeId) => setOverlay({ kind: "view", shotId: shot.id, takeId, prefer: "clip" })}
            onTakes={() => setOverlay({ kind: "takes", shotId: shot.id })}
            onGoPictures={() => onTab("pictures")}
            onEdit={() => setOverlay({ kind: "edit", shotId: shot.id })}
            onKeepMusic={(keep) => void story.op("edit_shot", { shotId: shot.id, keepClipMusic: keep })}
            onLinesVoice={(lineIds) => void story.op("line_voice", { shotId: shot.id, lineIds })}
            onRemake={() => void story.startBatch("redo-clip", [shot.id], false, false)} />
        );
      })}
      <ShotOverlays overlay={overlay} onClose={() => setOverlay(null)} story={story} project={project} guide={guide} deps={deps} />
    </div>
  );
}
