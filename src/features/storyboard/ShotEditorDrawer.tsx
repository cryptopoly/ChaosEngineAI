/**
 * The side drawer for one shot: prompts, where it starts and its length on top; seed, sound level, trims and speed
 * under "More" (`ShotMoreFields`, D0178); references, the end frame, the vocal, and importing footage
 * (`ShotImportFootage`). A character or place with no name says so and offers to name it, or to remove it when it
 * is empty.
 */
import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { useTranslation } from "react-i18next";
import { CloseIcon } from "../../components/icons/ActionIcons";
import { RunEstimateStrip, formatDuration, memoryRisk } from "../../components/RunEstimateStrip";
import { ConfirmDialog } from "./ConfirmDialog";
import type { ImageOutputArtifact, StoryboardBatchWhat, StoryboardProject, StoryboardReference, StoryboardShot, VideoOutputArtifact } from "../../types";
import { ShotEndFrame } from "./ShotEndFrame";
import { ShotImportFootage } from "./ShotImportFootage";
import { ShotMoreFields } from "./ShotMoreFields";
import { ShotVocalFields } from "./ShotVocalFields";
import type { RunOp } from "./useStoryboard";
import { canRedoClip, canRedoStill } from "./remakeLogic";
import { castInShot, isEmptyReference, isInEveryShot, toggleCastOut } from "./castLock";
import { useShotEstimates } from "./useShotEstimates";
import {
  draftFromShot,
  drawerEscapeAction,
  modelsMissingReason,
  shotPatchFromDraft,
  toggleReference,
  trapTabTarget,
  type ShotDraft,
} from "./storyboardLogic";
import { useLeadHold } from "./lead/LeadHold";

const FOCUSABLE =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

export interface ShotEditorDrawerProps {
  project: StoryboardProject;
  shot: StoryboardShot;
  index: number;
  imageGallery: ImageOutputArtifact[];
  videoGallery: VideoOutputArtifact[];
  busy: boolean;
  batchRunning: boolean;
  op: RunOp;
  /** "Make this shot" in the foot; left out on the flow's Pictures and Clips steps, which have their own Make. */
  onMake?: (shotId: string) => void;
  /** Redo clip only / Redo still only (S11). */
  onRedo?: (what: "redo-clip" | "redo-still", shotId: string) => void;
  onClose: () => void;
  /** A field to put the cursor in when the drawer opens (a Lengthen or Shorten fix); otherwise the drawer itself. */
  focusField?: "length";
  /** Reads the Image and Video galleries again, so Import footage lists what was made since they were read. */
  onRefreshGalleries?: () => void;
}

/** "Name it" for a character or place with no name, and "Remove" when it is empty too. */
function UnnamedActions({ reference, empty, busy, op, onRemoved }: {
  reference: StoryboardReference;
  empty: boolean;
  busy: boolean;
  op: RunOp;
  onRemoved: (refId: string) => void;
}) {
  const { t } = useTranslation("studio");
  const [naming, setNaming] = useState(false);
  const [name, setName] = useState("");
  async function save() {
    if (!name.trim()) return;
    if (await op("edit_reference", { refId: reference.id, name: name.trim() })) setNaming(false);
  }
  if (naming) {
    return (
      <span className="shot-editor__name-row">
        <input
          className="text-input"
          value={name}
          maxLength={200}
          autoFocus
          aria-label={t("board.references.name", { defaultValue: "Name" })}
          placeholder={t("board.references.name", { defaultValue: "Name" })}
          onChange={(event) => setName(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter") void save();
          }}
        />
        <button type="button" className="primary-button" disabled={busy || !name.trim()} onClick={() => void save()}>
          {t("board.editor.saveName", { defaultValue: "Save name" })}
        </button>
        <button type="button" className="secondary-button" onClick={() => setNaming(false)}>
          {t("storyboard.cancel", { defaultValue: "Cancel" })}
        </button>
      </span>
    );
  }
  return (
    <span className="shot-editor__name-row">
      <button type="button" className="secondary-button" disabled={busy} onClick={() => setNaming(true)}>
        {t("board.editor.nameIt", { defaultValue: "Name it" })}
      </button>
      {empty ? (
        <button
          type="button"
          className="secondary-button"
          disabled={busy}
          onClick={() => void op("remove_reference", { refId: reference.id }).then((ok) => ok && onRemoved(reference.id))}
        >
          {t("board.editor.removeEmpty", { defaultValue: "Remove" })}
        </button>
      ) : null}
    </span>
  );
}

export function ShotEditorDrawer({
  project, shot, index, imageGallery, videoGallery, busy, batchRunning, op, onMake, onRedo, onClose, focusField, onRefreshGalleries,
}: ShotEditorDrawerProps) {
  const { t } = useTranslation("studio");
  const [draft, setDraft] = useState<ShotDraft>(() => draftFromShot(shot));
  const [confirming, setConfirming] = useState(false);
  const opener = useRef<HTMLElement | null>(null);
  const root = useRef<HTMLElement>(null);
  const lengthInput = useRef<HTMLInputElement>(null);
  const characters = project.references.characters;
  const references = [...characters, ...project.references.places];
  const isCharacter = (reference: StoryboardReference) => characters.some((c) => c.id === reference.id);
  /** The name, or "Unnamed character" / "Unnamed place": never the id. */
  const labelOf = (reference: StoryboardReference) =>
    reference.name.trim() ||
    (isCharacter(reference)
      ? t("board.editor.unnamedCharacter", { defaultValue: "Unnamed character" })
      : t("board.editor.unnamedPlace", { defaultValue: "Unnamed place" }));
  /** A removed reference leaves the draft too, so Save does not send an id that is gone. */
  const forget = (refId: string) =>
    setDraft((current) => ({
      ...current,
      referenceImages: current.referenceImages.filter((id) => id !== refId),
      leftOut: current.leftOut.filter((id) => id !== refId),
    }));
  const inShot = castInShot(characters, draft);
  const patch = shotPatchFromDraft(shot, draft);
  const dirty = Object.keys(patch).length > 0;
  const number = index + 1;
  const redoClip = Boolean(onRedo) && canRedoClip(shot);
  const redoStill = Boolean(onRedo) && canRedoStill(shot);
  const kinds: StoryboardBatchWhat[] = [...(onMake ? ["both" as const] : []), ...(redoClip ? ["redo-clip" as const] : []), ...(redoStill ? ["redo-still" as const] : [])];
  const estimates = useShotEstimates(project.id, project.revision, shot.id, kinds, !batchRunning && !shot.locked);
  const make = estimates.both ?? null;
  // FU-474: no image or video model installed for this shot's work: Make this shot stays off and says why.
  const makeNoModel = modelsMissingReason(make);
  const tf = t as unknown as (key: string, options: Record<string, unknown>) => string;
  const hold = useLeadHold();
  const blocked = busy || batchRunning || shot.locked || dirty || hold !== null;
  const blockedTitle = hold ? hold : shot.locked
    ? t("board.shot.lockedNote", { defaultValue: "Locked shots are skipped by Make shots." })
    : dirty
      ? t("board.editor.saveFirst", { defaultValue: "Save your changes first." })
      : undefined;
  /** "Redo clip only · about 1 min 8 s", or the plain words when the time is not known. */
  function redoLabel(what: "redo-clip" | "redo-still") {
    const name = what === "redo-clip"
      ? t("board.remake.clip", { defaultValue: "Make the clip again" })
      : t("board.remake.still", { defaultValue: "Make the picture again" });
    const seconds = estimates[what]?.seconds;
    if (estimates[what] === undefined) return name;
    return seconds != null
      ? t("board.remake.timed", { defaultValue: "{action} · about {time}", action: name, time: formatDuration(tf, seconds) })
      : t("board.remake.untimed", { defaultValue: "{action} · time unknown", action: name });
  }

  // Focus goes into the drawer, and back to the card that opened it when it closes. The galleries are read again
  // so Import footage is not a list from when a studio tab was last open.
  useEffect(() => {
    onRefreshGalleries?.();
    opener.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    if (focusField === "length" && lengthInput.current) {
      lengthInput.current.focus();
      lengthInput.current.select();
    } else {
      root.current?.focus();
    }
    return () => {
      const back = opener.current;
      if (back && back.isConnected) back.focus();
    };
  }, []);

  const [endOpen, setEndOpen] = useState(Boolean(shot.endImage));
  const [vocalOpen, setVocalOpen] = useState(Boolean(shot.vocalClip));

  /** Close, but ask first when there are edits that were not saved. */
  function requestClose() {
    if (dirty) setConfirming(true);
    else onClose();
  }
  const closeRef = useRef(requestClose);
  closeRef.current = requestClose;

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const action = drawerEscapeAction({ key: event.key, isComposing: event.isComposing || event.keyCode === 229, dirty, confirming });
      if (action !== "none") closeRef.current();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [dirty, confirming]);

  /** Tab stays inside the drawer. */
  function trapTab(event: ReactKeyboardEvent<HTMLElement>) {
    if (event.key !== "Tab" || !root.current) return;
    const stops = Array.from(root.current.querySelectorAll<HTMLElement>(FOCUSABLE));
    const next = trapTabTarget(stops.length, stops.indexOf(document.activeElement as HTMLElement), event.shiftKey);
    if (next === null) return;
    event.preventDefault();
    stops[next]?.focus();
  }

  function set<K extends keyof ShotDraft>(key: K, value: ShotDraft[K]) {
    setDraft((current) => ({ ...current, [key]: value }));
  }

  async function save() {
    if (!dirty) return;
    await op("edit_shot", { shotId: shot.id, ...patch });
  }

  return (
    <>
    <aside
      className="drawer shot-editor"
      ref={root}
      tabIndex={-1}
      role="dialog"
      aria-modal="true"
      aria-labelledby="shot-editor-title"
      onKeyDown={trapTab}
    >
      <div className="drawer__head">
        <h3 id="shot-editor-title">
          {shot.title.trim()
            ? t("board.editor.titleNamed", { defaultValue: "Shot {n}: {title}", n: number, title: shot.title.trim() })
            : t("board.editor.title", { defaultValue: "Shot {n}", n: number })}
        </h3>
        <button
          type="button"
          className="secondary-button icon-button"
          aria-label={t("storyboard.close", { defaultValue: "Close" })}
          title={t("storyboard.close", { defaultValue: "Close" })}
          onClick={requestClose}
        >
          <CloseIcon />
        </button>
      </div>

      <div className="drawer__body">
        <label className="control-stack">
          <span className="eyebrow">{t("board.editor.stillPrompt", { defaultValue: "What we see" })}</span>
          <textarea className="text-area" rows={4} maxLength={4000} value={draft.stillPrompt} onChange={(e) => set("stillPrompt", e.target.value)} />
        </label>
        <label className="control-stack">
          <span className="eyebrow">{t("board.editor.motionPrompt", { defaultValue: "What moves" })}</span>
          <textarea className="text-area" rows={3} maxLength={4000} value={draft.motionPrompt} onChange={(e) => set("motionPrompt", e.target.value)} />
        </label>

        <div className="shot-editor__grid">
          <label className="control-stack">
            <span className="eyebrow">{t("board.editor.startFrom", { defaultValue: "Start from" })}</span>
            <select className="text-input" value={draft.startFrom} onChange={(e) => set("startFrom", e.target.value as ShotDraft["startFrom"])}>
              <option value="generate">{t("board.editor.startFromGenerate", { defaultValue: "A new picture" })}</option>
              <option value="upload">{t("board.editor.startFromUpload", { defaultValue: "My image" })}</option>
              <option value="previous-shot">{t("board.editor.startFromPrevious", { defaultValue: "Last frame of the previous shot" })}</option>
              <option value="text">{t("board.editor.startFromText", { defaultValue: "Text only (no picture)" })}</option>
            </select>
          </label>
          <label className="control-stack">
            <span className="eyebrow">{t("board.editor.length", { defaultValue: "Length (s)" })}</span>
            <input ref={lengthInput} className="text-input" type="number" min={0.5} max={60} step={0.5} value={draft.seconds} onChange={(e) => set("seconds", e.target.value)} />
          </label>
        </div>
        <ShotMoreFields project={project} draft={draft} onChange={setDraft} />

        <fieldset className="shot-editor__refs">
          <legend className="eyebrow">{t("board.editor.references", { defaultValue: "References" })}</legend>
          {references.length === 0 ? (
            <p className="muted-text">
              {t("board.editor.noCast", { defaultValue: "No cast in this project. That is fine: a shot can stand alone. Add characters or places on the Cast step to keep a look." })}
            </p>
          ) : (
            <>
              {characters.length > 0 ? (
                <p className="muted-text">
                  {inShot.length > 0
                    ? t("board.editor.castInShot", { defaultValue: "In this shot: {names}", names: inShot.map(labelOf).join(", ") })
                    : t("board.editor.castNone", { defaultValue: "No character in this shot." })}
                </p>
              ) : null}
              {references.map((reference) =>
                isEmptyReference(reference) ? (
                  <div key={reference.id} className="shot-editor__every shot-editor__empty-ref" data-ref-id={reference.id}>
                    <span>
                      {labelOf(reference)}{" "}
                      <span className="muted-text">
                        {t("board.editor.emptyRef", { defaultValue: "No name, words or picture yet, so no shot uses it." })}
                      </span>
                    </span>
                    <UnnamedActions reference={reference} empty busy={busy} op={op} onRemoved={forget} />
                  </div>
                ) : isInEveryShot(reference) ? (
                  <div key={reference.id} className="shot-editor__every">
                    <span>
                      {labelOf(reference)}{" "}
                      <span className="badge subtle">{t("board.editor.castEveryShot", { defaultValue: "In every shot" })}</span>
                    </span>
                    {reference.name.trim() ? null : <UnnamedActions reference={reference} empty={false} busy={busy} op={op} onRemoved={forget} />}
                    <label className="check-row">
                      <input
                        type="checkbox"
                        checked={draft.leftOut.includes(reference.id)}
                        onChange={() => set("leftOut", toggleCastOut(draft.leftOut, reference.id))}
                      />
                      {t("board.editor.leaveOut", { defaultValue: "Leave out of this shot" })}
                    </label>
                  </div>
                ) : (
                  <div key={reference.id} className="shot-editor__every">
                    <label className="check-row">
                      <input
                        type="checkbox"
                        checked={draft.referenceImages.includes(reference.id)}
                        onChange={() => set("referenceImages", toggleReference(draft.referenceImages, reference.id))}
                      />
                      {labelOf(reference)}
                    </label>
                    {reference.name.trim() ? null : <UnnamedActions reference={reference} empty={false} busy={busy} op={op} onRemoved={forget} />}
                  </div>
                ),
              )}
              {characters.length > 0 ? (
                <p className="muted-text">
                  {t("board.editor.lipSyncSeparate", { defaultValue: "A character in the shot does not have to sing. Lip sync is set for each shot on its own, under Vocal for lip sync." })}
                </p>
              ) : null}
            </>
          )}
        </fieldset>

        {/* Folded, each with a one-line summary (STUDIO-12): most shots use neither. Open when the shot has one. */}
        <details className="shot-editor__fold" open={endOpen} onToggle={(event) => setEndOpen(event.currentTarget.open)}>
          <summary>
            <span className="eyebrow">{t("board.editor.endFrame", { defaultValue: "End frame" })}</span>
            <span className="muted-text">
              {shot.endImage
                ? t("board.editor.endFrameSet", { defaultValue: "Set: the clip finishes on this picture" })
                : t("board.editor.endFrameNone", { defaultValue: "None: the clip ends where its motion takes it" })}
            </span>
          </summary>
          <ShotEndFrame project={project} shot={shot} number={number} imageGallery={imageGallery} disabled={busy || batchRunning} op={op} />
        </details>

        <details className="shot-editor__fold" open={vocalOpen} onToggle={(event) => setVocalOpen(event.currentTarget.open)}>
          <summary>
            <span className="eyebrow">{t("board.editor.vocal", { defaultValue: "Vocal for lip sync" })}</span>
            <span className="muted-text">
              {shot.vocalClip
                ? t("board.editor.vocalSet", { defaultValue: "Attached: the mouth follows it" })
                : t("board.editor.vocalNone", { defaultValue: "None: an ordinary clip" })}
            </span>
          </summary>
          <ShotVocalFields project={project} shot={shot} disabled={busy || batchRunning} op={op} />
        </details>

        <ShotImportFootage
          project={project}
          shot={shot}
          imageGallery={imageGallery}
          videoGallery={videoGallery}
          busy={busy}
          op={op}
          onImported={() => {
            if (!root.current?.contains(document.activeElement)) root.current?.focus();
          }}
        />
      </div>

      <div className="drawer__foot">
        {/* Save and Revert stay in view while the drawer scrolls (STUDIO-12). */}
        <div className="shot-editor__actions shot-editor__save">
          <button type="button" className="primary-button" disabled={!dirty || busy} onClick={() => void save()}>
            {t("board.editor.save", { defaultValue: "Save changes" })}
          </button>
          <button type="button" className="secondary-button" disabled={!dirty} onClick={() => setDraft(draftFromShot(shot))}>
            {t("board.editor.revert", { defaultValue: "Revert" })}
          </button>
          {dirty ? <span className="muted-text" role="status">{t("board.editor.unsaved", { defaultValue: "Not saved yet" })}</span> : null}
        </div>
        {redoClip || redoStill ? (
          <div className="shot-editor__redo" role="group" aria-label={t("board.remake.label", { defaultValue: "Redo one half of the take" })}>
            {redoClip ? (
              <button
                type="button"
                className="secondary-button"
                disabled={blocked || modelsMissingReason(estimates["redo-clip"]) !== null}
                title={blockedTitle ?? modelsMissingReason(estimates["redo-clip"]) ?? t("board.remake.clipTitle", { defaultValue: "A new take that keeps this picture and makes a new clip with a new seed." })}
                onClick={() => onRedo?.("redo-clip", shot.id)}
              >
                {redoLabel("redo-clip")}
              </button>
            ) : null}
            {redoStill ? (
              <button
                type="button"
                className="secondary-button"
                disabled={blocked || modelsMissingReason(estimates["redo-still"]) !== null}
                title={blockedTitle ?? modelsMissingReason(estimates["redo-still"]) ?? t("board.remake.stillTitle", { defaultValue: "A new picture with a new seed. The clip stays until you make it again, and the shot shows it is behind." })}
                onClick={() => onRedo?.("redo-still", shot.id)}
              >
                {redoLabel("redo-still")}
              </button>
            ) : null}
          </div>
        ) : null}
        {onMake ? (
        <RunEstimateStrip
          compactUnknown
          seconds={make?.seconds ?? null}
          peakGb={make?.peakGb ?? null}
          totalGb={make?.totalGb ?? null}
          cardMemoryUnknown={make?.cardMemoryUnknown}
          diskMb={make?.diskMb ?? null}
          basis={make?.basis ?? null}
          risk={memoryRisk(make?.peakGb ?? null, make?.totalGb ?? null, "safe")}
          chatUnloads={make?.room === "chat-unloads"}
          action={
            <button
              type="button"
              className="primary-button"
              disabled={blocked || makeNoModel !== null}
              title={blockedTitle ?? makeNoModel ?? undefined}
              onClick={() => onMake?.(shot.id)}
            >
              {t("board.makeOne", { defaultValue: "Make this shot" })}
            </button>
          }
        />
        ) : null}
        {onMake && makeNoModel ? <p className="muted-text" role="note">{makeNoModel}</p> : null}
      </div>
    </aside>
    {confirming ? (
      <ConfirmDialog
        title={t("board.editor.discardTitle", { defaultValue: "Discard your changes?" })}
        body={<p>{t("board.editor.discardBody", { defaultValue: "This shot has edits that were not saved. Closing now throws them away." })}</p>}
        confirmLabel={t("board.editor.discard", { defaultValue: "Discard changes" })}
        danger
        onConfirm={() => {
          setConfirming(false);
          onClose();
        }}
        onCancel={() => setConfirming(false)}
      />
    ) : null}
    </>
  );
}
