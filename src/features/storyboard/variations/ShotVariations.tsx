/**
 * The Variations panel of one shot: its takes grouped by picture, one row per picture with the clips made from it,
 * so one can be picked. Use this puts a take in the film (pick_take); Discard and Discard the others take takes out
 * (remove_takes, one Undo brings them back); two ticked takes open Compare; More pictures and More clips from this
 * picture ask how many and what it costs before anything is queued. A running variations run shows its steps as
 * placeholders where they will land. A variation never becomes the take in use until Use this.
 *
 * A modal dialog (a sheet from the bottom on a narrow screen), or with `compact` a plain section for the Board's side
 * column.
 */
import { useEffect, useRef, useState, type CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import { CloseIcon, PlusIcon } from "../../../components/icons/ActionIcons";
import { useDialogFocus } from "../../../hooks/useDialogFocus";
import type {
  JobProgress,
  StoryboardBatchRecord,
  StoryboardProject,
  StoryboardShot,
  StoryboardSize,
  StoryboardTakeQuality,
  VariationCount,
} from "../../../types";
import { useLeadHold } from "../lead/LeadHold";
import { MediaViewer, shotViewerItems, type ViewerTakeActions } from "../MediaViewer";
import type { TFn } from "../qualityText";
import { isVariationBatch, runLostFiles } from "../storyboardLogic";
import { TakeCompare } from "../TakeCompare";
import type { UseStoryboardResult } from "../useStoryboard";
import { MorePopover } from "./MorePopover";
import { markSeen, rememberClipSource, rememberedClipSource, seenTakes } from "./sessionMemory";
import { useVariationEstimate } from "./useVariationEstimate";
import {
  canMoreClips,
  canMoreStills,
  clipSource,
  clipsFromPicture,
  defaultCount,
  defaultDraft,
  newTakeIds,
  otherTakeIds,
  placeholderRowKey,
  startArgs,
  stepSource,
  takeLimitText,
  takeNames,
  variationPlaceholders,
  variationRequest,
  variationRows,
  variationStepName,
  type VariationAction,
  type VariationPlaceholder,
  type VariationRow,
} from "./variationsLogic";
import { PlaceholderTile, VariationTile } from "./VariationTile";
import "./variations.css";

export interface ShotVariationsProps {
  projectId: string;
  project: StoryboardProject;
  shot: StoryboardShot;
  /** The shot's number in the film, from 1. */
  number: number;
  /** `undo` (optional) puts an Undo beside "discarded"; `waitingRuns` (optional) adds the steps of runs waiting their turn. */
  story: Pick<UseStoryboardResult, "op" | "startBatch" | "batch" | "batchProgress" | "busy"> &
    Partial<Pick<UseStoryboardResult, "undo" | "waitingRuns">>;
  quality?: Record<string, StoryboardTakeQuality>;
  target?: StoryboardSize | null;
  /** The size a draft is made at (`guide.quality.draftSize`), named on the Draft choice. */
  draftSize?: StoryboardSize | null;
  /** The Board's side column: a compact panel, not a dialog. */
  compact?: boolean;
  /** Open with the count-and-time popover ready for this action. */
  start?: { action: VariationAction; takeId?: string };
  onClose?: () => void;
}

interface Notice {
  text: string;
  undo: boolean;
  /** The revision the discard made, read on the next render: Undo shows while it is what Undo takes back (B1512). */
  revision?: number;
  /** "Started…": cleared once the shot has nothing left on the way. */
  started?: boolean;
}

export function ShotVariations({ projectId, project, shot, number, story, quality, target, draftSize, compact, start, onClose }: ShotVariationsProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const hold = useLeadHold();
  const dialog = useRef<HTMLDivElement>(null);
  const [popover, setPopover] = useState<{ action: VariationAction; takeId?: string } | null>(start ?? null);
  const [count, setCount] = useState<VariationCount>(() => defaultCount(start?.action ?? "more-stills"));
  const [draft, setDraft] = useState<boolean>(() =>
    start ? defaultDraft(shot, start.action, { takeId: start.takeId, target, draftSize, quality }) : true,
  );
  const [ticked, setTicked] = useState<string[]>([]);
  const [viewing, setViewing] = useState<{ takeId: string; prefer: "clip" | "still" } | null>(null);
  const [comparing, setComparing] = useState(false);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [starting, setStarting] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const [, setSeenVersion] = useState(0);
  const closeAll = onClose ?? (() => undefined);
  useDialogFocus(dialog, { onEscape: viewing || comparing ? undefined : closeAll, active: !compact });

  const idBase = `variations-${shot.id}${compact ? "-side" : ""}`;
  const shotName = t("board.shot.untitled", { defaultValue: "Shot {n}", n: number });
  const fresh = newTakeIds(project, shot, seenTakes(projectId));
  const rows = variationRows(shot, fresh);
  // The running run's steps, then those of runs waiting their turn behind it.
  const runs = [runLostFiles(story.batch, project.shots) ? null : story.batch, ...(story.waitingRuns ?? [])].filter((run): run is StoryboardBatchRecord => Boolean(run) && isVariationBatch(run!));
  const placeholders = runs.flatMap((run) => variationPlaceholders(run, shot));
  const startedFrom = rememberedClipSource(projectId, shot.id);
  const rowKeyOf = (placeholder: VariationPlaceholder) => placeholderRowKey(shot, placeholder.batch, startedFrom);
  const pending = placeholders.filter((p) => p.state !== "failed").length;
  // "Started…" stays until nothing is on the way for this shot any more.
  const onTheWay = pending > 0;
  const wasOnTheWay = useRef(onTheWay);
  useEffect(() => {
    if (wasOnTheWay.current && !onTheWay) setNotice((current) => (current?.started ? null : current));
    wasOnTheWay.current = onTheWay;
  }, [onTheWay]);
  useEffect(() => {
    if (notice?.undo && notice.revision === undefined) setNotice({ ...notice, revision: project.revision });
  }, [notice, project.revision]);
  // Undo takes back the change on top of the undo stack: once that is not the discard, the notice's Undo goes.
  const undoTop = project.undoStack?.[project.undoStack.length - 1];
  const canUndo = Boolean(notice?.undo) && (notice?.revision === undefined || undoTop === notice.revision);
  const progress = (story.batchProgress ?? null) as JobProgress | null;
  const live = progress && !("paused" in progress) && typeof progress.innerStep === "number" && typeof progress.innerTotal === "number" && progress.innerTotal > 0
    ? { step: progress.innerStep, total: progress.innerTotal }
    : null;
  const others = otherTakeIds(shot);
  const busy = story.busy;
  const tickedLive = ticked.filter((id) => shot.takes.some((take) => take.id === id));
  const stillsOk = canMoreStills(shot);
  const clipsOk = canMoreClips(shot);
  const fromPicture = clipsFromPicture(shot);
  const locked = shot.locked ? t("variations.locked", { defaultValue: "Shot {n} is locked. Unlock it to make variations.", n: number }) : null;

  // ---- names ----
  const pictureName = (row: VariationRow) =>
    row.number > 0 ? t("variations.picture", { defaultValue: "Picture {n}", n: row.number }) : t("variations.noPicture", { defaultValue: "No picture" });
  const clipName = (n: number) => t("variations.clip", { defaultValue: "Clip {n}", n });
  // The same names the takes strip, the viewers and Compare use.
  const takeName = takeNames(tf, shot);
  // A step on its way, counted within its run as the run bar and the card count it: "Clip 1 of 4".
  const stepName = (placeholder: VariationPlaceholder) => variationStepName(tf, placeholder.kind, placeholder.variation, placeholder.total);

  // ---- the request ----
  const source = popover?.action === "more-clips" ? clipSource(shot, popover.takeId) : null;
  const request = popover
    ? variationRequest(popover.action, [shot.id], count, draft, popover.action === "more-clips" ? source?.id : undefined)
    : null;
  const { estimate, loading } = useVariationEstimate(projectId, project.revision, request);
  const sourceRow = source ? rows.find((row) => row.group.picture.id === source.id || row.group.clips.some((c) => c.id === source.id) || row.group.stillOnly?.some((c) => c.id === source.id)) : null;
  const noSource =
    popover?.action === "more-clips" && fromPicture && !source
      ? t("variations.noSource", { defaultValue: "This shot has no picture to start clips from. Make a picture first." })
      : null;
  const blocked = hold ?? locked ?? takeLimitText(tf, number, shot.takes.length + pending, count) ?? noSource;

  function openPopover(action: VariationAction, takeId?: string) {
    setPopover({ action, takeId });
    setCount(defaultCount(action));
    setDraft(defaultDraft(shot, action, { takeId, target, draftSize, quality }));
    setFailed(null);
    setNotice(null);
  }

  async function startRun() {
    if (!request || blocked) return;
    setStarting(true);
    setFailed(null);
    const ok = await story.startBatch(...startArgs(request));
    setStarting(false);
    if (!ok) {
      setFailed(t("variations.notStarted", { defaultValue: "It did not start. Try again in a moment." }));
      return;
    }
    if (request.what === "more-clips" && request.takeId) rememberClipSource(projectId, shot.id, request.takeId);
    setPopover(null);
    setNotice({ text: t("variations.started", { defaultValue: "Started. The new variations show here as they are made." }), undo: false, started: true });
  }

  async function use(takeId: string) {
    markSeen(projectId, [takeId]);
    const ok = await story.op("pick_take", { shotId: shot.id, takeId });
    if (ok) setNotice({ text: t("variations.used", { defaultValue: "{name} is in the film now.", name: takeName(takeId) }), undo: false });
    return ok;
  }

  async function discard(takeIds: string[], name?: string) {
    if (takeIds.length === 0) return;
    const ok = await story.op("remove_takes", { shotId: shot.id, takeIds });
    if (!ok) return;
    setTicked((current) => current.filter((id) => !takeIds.includes(id)));
    setNotice({
      text: name
        ? t("variations.discarded", { defaultValue: "{name} discarded.", name })
        : t("variations.discardedMany", { defaultValue: "{n, plural, one {# take discarded.} other {# takes discarded.}}", n: takeIds.length }),
      undo: Boolean(story.undo),
    });
  }

  async function undo() {
    if (await story.undo?.()) setNotice({ text: t("variations.undone", { defaultValue: "Undone." }), undo: false });
  }

  function open(takeId: string, prefer: "clip" | "still") {
    markSeen(projectId, [takeId]);
    setSeenVersion((n) => n + 1);
    setViewing({ takeId, prefer });
  }

  /** Try again: one more of the same kind, at the size and from the picture the failed step used. */
  function retry(placeholder: VariationPlaceholder) {
    const batch = placeholder.batch;
    const step = stepSource(placeholder.result);
    const takeId = batch.what === "more-clips" ? step.fromTake ?? rememberedClipSource(projectId, shot.id) ?? undefined : undefined;
    void story.startBatch(batch.what, [shot.id], false, step.draft ?? batch.draft ?? null, { count: 1, ...(takeId ? { takeId } : {}) });
  }

  const placeholderTile = (placeholder: VariationPlaceholder) => (
    <PlaceholderTile
      key={placeholder.key}
      placeholder={placeholder}
      name={stepName(placeholder)}
      step={placeholder.state === "running" && placeholder.batch.id === story.batch?.id ? live : null}
      blocked={hold ?? locked}
      onRetry={() => retry(placeholder)}
    />
  );

  const clipPlaceholders = placeholders.filter((p) => p.kind === "clip");
  const stillPlaceholders = placeholders.filter((p) => p.kind === "still");
  const rowKeys = new Set(rows.map((row) => row.key));
  // Clips on their way for a picture that has no row yet (a shot with no take): a row of their own.
  const strayClips = clipPlaceholders.filter((p) => !rowKeys.has(rowKeyOf(p) ?? ""));
  const morePicturesTitle = hold ?? locked ?? undefined;

  /** The take More clips on a row starts from: the take in use when it holds this picture, else the picture's first. */
  const rowSource = (row: VariationRow) =>
    [row.group.picture, ...row.group.clips, ...(row.group.stillOnly ?? [])].find((take) => take.id === shot.activeTake) ??
    row.group.stillOnly?.[0] ??
    row.group.picture;

  function renderRow(row: VariationRow) {
    const label = pictureName(row);
    const here = clipPlaceholders.filter((p) => rowKeyOf(p) === row.key);
    return (
      <li key={row.key} className="variations__row" aria-label={label}>
        <div className="variations__picture">
          {row.picture ? (
            <VariationTile
              projectId={projectId}
              tile={row.picture}
              name={label}
              quality={quality?.[row.picture.take.id]}
              target={target}
              ticked={tickedLive.includes(row.picture.take.id)}
              canTick={tickedLive.length < 2}
              disabled={busy}
              useTitle={t("variations.stillOnly", { defaultValue: "This picture has no clip yet. The film leaves this shot out until one is made." })}
              onOpen={() => open(row.picture!.take.id, "still")}
              onUse={() => void use(row.picture!.take.id)}
              onDiscard={() => void discard([row.picture!.take.id], label)}
              onTick={(on) => setTicked((current) => (on ? [...current, row.picture!.take.id].slice(-2) : current.filter((id) => id !== row.picture!.take.id)))}
            />
          ) : (
            <p className="variations__no-picture muted-text">{label}</p>
          )}
        </div>
        <div className="variations__clips">
          {row.clips.map((tile, i) => (
            <VariationTile
              key={tile.take.id}
              projectId={projectId}
              tile={tile}
              name={clipName(i + 1)}
              fullName={takeName(tile.take.id)}
              quality={quality?.[tile.take.id]}
              target={target}
              ticked={tickedLive.includes(tile.take.id)}
              canTick={tickedLive.length < 2}
              disabled={busy}
              onOpen={() => open(tile.take.id, "clip")}
              onUse={() => void use(tile.take.id)}
              onDiscard={() => void discard([tile.take.id], takeName(tile.take.id))}
              onTick={(on) => setTicked((current) => (on ? [...current, tile.take.id].slice(-2) : current.filter((id) => id !== tile.take.id)))}
            />
          ))}
          {here.map(placeholderTile)}
          {row.clips.length === 0 && here.length === 0 ? (
            <p className="variations__empty muted-text">{t("variations.noClipYet", { defaultValue: "No clip yet" })}</p>
          ) : null}
          {row.canMoreClips ? (
            <button
              type="button"
              className="secondary-button variations__more"
              disabled={hold !== null || Boolean(locked)}
              title={morePicturesTitle}
              aria-label={t("variations.moreClipsFromNamed", { defaultValue: "More clips from {name}", name: label })}
              onClick={() => openPopover("more-clips", rowSource(row).id)}
            >
              <PlusIcon aria-hidden="true" /> {t("variations.moreClips", { defaultValue: "More clips" })}
            </button>
          ) : null}
        </div>
        {row.stillOnlyInFilm ? (
          <div className="variations__still-only callout warning">
            <p>{t("variations.stillOnly", { defaultValue: "This picture has no clip yet. The film leaves this shot out until one is made." })}</p>
            <button
              type="button"
              className="secondary-button"
              disabled={busy || hold !== null || Boolean(locked)}
              title={hold ?? locked ?? undefined}
              onClick={() => void story.startBatch("clip", [shot.id])}
            >
              {t("variations.makeItsClip", { defaultValue: "Make its clip" })}
            </button>
          </div>
        ) : null}
      </li>
    );
  }

  const popoverSource = popover?.action === "more-clips" && sourceRow && sourceRow.number > 0
    ? t("variations.from", { defaultValue: "From {name}", name: pictureName(sourceRow) })
    : null;

  const body = (
    <>
      <div className="variations__head">
        <div className="variations__heading">
          <h3 id={`${idBase}-title`}>{t("variations.title", { defaultValue: "{shot} · Variations", shot: shotName })}</h3>
          <p className="muted-text">
            {shot.takes.length > 0
              ? t("variations.summary", {
                  defaultValue: "{n, plural, one {# take} other {# takes}}. Use this puts one in the film.",
                  n: shot.takes.length,
                })
              : t("variations.none", { defaultValue: "No takes yet." })}
          </p>
        </div>
        {compact ? null : (
          <button
            type="button"
            className="secondary-button icon-button"
            aria-label={t("storyboard.close", { defaultValue: "Close" })}
            title={t("storyboard.close", { defaultValue: "Close" })}
            onClick={closeAll}
          >
            <CloseIcon />
          </button>
        )}
      </div>

      {popover ? (
        <MorePopover
          idBase={`${idBase}-more`}
          action={popover.action}
          source={popoverSource}
          count={count}
          onCount={setCount}
          draft={draft}
          onDraft={setDraft}
          sizes={{ draft: draftSize, full: target }}
          total={count}
          estimate={estimate}
          loading={loading}
          blocked={blocked}
          starting={starting}
          failed={failed}
          onStart={() => void startRun()}
          onCancel={() => setPopover(null)}
        />
      ) : null}

      <ul className="variations__rows">
        {rows.map(renderRow)}
        {strayClips.length > 0 ? (
          <li className="variations__row" aria-label={t("variations.coming", { defaultValue: "On the way" })}>
            <div className="variations__picture" />
            <div className="variations__clips">{strayClips.map(placeholderTile)}</div>
          </li>
        ) : null}
        {stillPlaceholders.map((p) => (
          <li key={p.key} className="variations__row" aria-label={stepName(p)}>
            <div className="variations__picture">{placeholderTile(p)}</div>
            <div className="variations__clips" />
          </li>
        ))}
      </ul>

      <div className="variations__foot">
        {stillsOk ? (
          <button
            type="button"
            className="secondary-button"
            disabled={hold !== null || Boolean(locked)}
            title={morePicturesTitle}
            onClick={() => openPopover("more-stills")}
          >
            <PlusIcon aria-hidden="true" /> {t("variations.morePictures", { defaultValue: "More pictures" })}
          </button>
        ) : null}
        {clipsOk && !fromPicture ? (
          <button
            type="button"
            className="secondary-button"
            disabled={hold !== null || Boolean(locked)}
            title={morePicturesTitle}
            onClick={() => openPopover("more-clips")}
          >
            <PlusIcon aria-hidden="true" /> {t("variations.moreClips", { defaultValue: "More clips" })}
          </button>
        ) : null}
        {shot.takes.length > 1 ? (
          <button
            type="button"
            className="secondary-button"
            disabled={tickedLive.length !== 2}
            title={t("variations.compareTitle", { defaultValue: "Tick two takes, then compare them side by side." })}
            onClick={() => {
              markSeen(projectId, tickedLive);
              setComparing(true);
            }}
          >
            {t("variations.compare", { defaultValue: "Compare the two ticked" })}
          </button>
        ) : null}
        {others.length > 0 ? (
          <button
            type="button"
            className="secondary-button"
            disabled={busy}
            title={t("variations.discardOthersTitle", { defaultValue: "Takes out every take but the one in the film. Undo brings them back." })}
            onClick={() => void discard(others)}
          >
            {t("variations.discardOthers", { defaultValue: "Discard the others" })}
          </button>
        ) : null}
      </div>
      <div className="variations__notice" role="status" aria-live="polite">
        {notice ? (
          <>
            <span>{notice.text}</span>
            {canUndo ? (
              <button type="button" className="secondary-button" disabled={busy} onClick={() => void undo()}>
                {t("board.undo", { defaultValue: "Undo" })}
              </button>
            ) : null}
          </>
        ) : null}
      </div>
    </>
  );

  const viewerActions: ViewerTakeActions = {
    activeTake: shot.activeTake,
    onUse: (takeId) => void use(takeId),
    onMoreClips: clipsOk
      ? (takeId) => {
          setViewing(null);
          openPopover("more-clips", fromPicture ? takeId : undefined);
        }
      : undefined,
    fromPicture,
    onMorePictures: stillsOk
      ? () => {
          setViewing(null);
          openPopover("more-stills");
        }
      : undefined,
    onDiscard: (takeId) => void discard([takeId], takeName(takeId)),
    makeOff: hold ?? locked,
    disabled: busy,
  };

  const children = (
    <>
      {viewing ? (
        <MediaViewer
          projectId={projectId}
          {...shotViewerItems(shot, (_n, item) => `${shotName} · ${takeName(item.id)}`, viewing.takeId, viewing.prefer)}
          takeActions={viewerActions}
          onClose={() => setViewing(null)}
        />
      ) : null}
      {comparing && tickedLive.length === 2 ? (
        <TakeCompare
          projectId={projectId}
          shot={shot}
          number={number}
          disabled={busy}
          pair={[tickedLive[0], tickedLive[1]]}
          onPick={(takeId) => use(takeId)}
          onClose={() => setComparing(false)}
          quality={quality}
          target={target}
          nameOf={takeName}
        />
      ) : null}
    </>
  );

  // Tiles take the film's shape (a portrait film has portrait tiles).
  const width = project.defaults?.width ?? 0;
  const height = project.defaults?.height ?? 0;
  const shape = (width > 0 && height > 0 ? { "--variation-ratio": `${width} / ${height}` } : {}) as CSSProperties;

  if (compact) {
    return (
      <section className="variations variations--compact" style={shape} aria-labelledby={`${idBase}-title`}>
        {body}
        {children}
      </section>
    );
  }
  return (
    <>
      <div className="modal-overlay picker-overlay variations-overlay" onMouseDown={(event) => event.target === event.currentTarget && closeAll()}>
        <div ref={dialog} className="modal-content variations" style={shape} role="dialog" aria-modal="true" aria-labelledby={`${idBase}-title`}>
          {body}
        </div>
      </div>
      {children}
    </>
  );
}
