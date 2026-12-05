/** The side drawer for one shot: prompts, length, seed, trims, references, and importing footage. */
import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { useTranslation } from "react-i18next";
import { CloseIcon } from "../../components/icons/ActionIcons";
import { RunEstimateStrip, formatDuration, memoryRisk } from "../../components/RunEstimateStrip";
import { ConfirmDialog } from "./ConfirmDialog";
import type { ImageOutputArtifact, StoryboardBatchWhat, StoryboardProject, StoryboardShot, VideoOutputArtifact } from "../../types";
import { PathField } from "./PathField";
import { ReferenceImagePicker } from "./ReferenceImagePicker";
import { ProjectImage } from "./ProjectMedia";
import { ShotVocalFields } from "./ShotVocalFields";
import type { RunOp } from "./useStoryboard";
import { canRedoClip, canRedoStill } from "./remakeLogic";
import { castInShot, isInEveryShot, toggleCastOut } from "./castLock";
import { clipSoundDraftOn, clipSoundDraftValue, hasSong } from "./mixer/clipSound";
import { useShotEstimates } from "./useShotEstimates";
import {
  draftFromShot,
  drawerEscapeAction,
  importKindOf,
  modelsMissingReason,
  shotPatchFromDraft,
  toggleReference,
  trapTabTarget,
  type ShotDraft,
} from "./storyboardLogic";

const GALLERY_LIMIT = 8;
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
  onMake: (shotId: string) => void;
  /** Redo clip only / Redo still only (S11). */
  onRedo?: (what: "redo-clip" | "redo-still", shotId: string) => void;
  onClose: () => void;
  /** A field to put the cursor in when the drawer opens (a Lengthen or Shorten fix); otherwise the drawer itself. */
  focusField?: "length";
}

export function ShotEditorDrawer({
  project, shot, index, imageGallery, videoGallery, busy, batchRunning, op, onMake, onRedo, onClose, focusField,
}: ShotEditorDrawerProps) {
  const { t } = useTranslation("studio");
  const [draft, setDraft] = useState<ShotDraft>(() => draftFromShot(shot));
  const [importError, setImportError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);
  const [pickingEnd, setPickingEnd] = useState(false);
  const opener = useRef<HTMLElement | null>(null);
  const root = useRef<HTMLElement>(null);
  const lengthInput = useRef<HTMLInputElement>(null);
  const characters = project.references.characters;
  const references = [...characters, ...project.references.places];
  const inShot = castInShot(characters, draft);
  const patch = shotPatchFromDraft(shot, draft);
  const dirty = Object.keys(patch).length > 0;
  const number = index + 1;
  const redoClip = Boolean(onRedo) && canRedoClip(shot);
  const redoStill = Boolean(onRedo) && canRedoStill(shot);
  const kinds: StoryboardBatchWhat[] = ["both", ...(redoClip ? ["redo-clip" as const] : []), ...(redoStill ? ["redo-still" as const] : [])];
  const estimates = useShotEstimates(project.id, project.revision, shot.id, kinds, !batchRunning && !shot.locked);
  const make = estimates.both ?? null;
  // FU-474: no image or video model installed for this shot's work: Make this shot stays off and says why.
  const makeNoModel = modelsMissingReason(make);
  const tf = t as unknown as (key: string, options: Record<string, unknown>) => string;
  const blocked = busy || batchRunning || shot.locked || dirty;
  const blockedTitle = shot.locked
    ? t("board.shot.lockedNote", { defaultValue: "Locked shots are skipped by Make shots." })
    : dirty
      ? t("board.editor.saveFirst", { defaultValue: "Save your changes first." })
      : undefined;
  /** "Redo clip only · about 1 min 8 s", or the plain words when the time is not known. */
  function redoLabel(what: "redo-clip" | "redo-still") {
    const name = what === "redo-clip"
      ? t("board.remake.clip", { defaultValue: "Redo clip only" })
      : t("board.remake.still", { defaultValue: "Redo still only" });
    const seconds = estimates[what]?.seconds;
    if (estimates[what] === undefined) return name;
    return seconds != null
      ? t("board.remake.timed", { defaultValue: "{action} · about {time}", action: name, time: formatDuration(tf, seconds) })
      : t("board.remake.untimed", { defaultValue: "{action} · time unknown", action: name });
  }

  // Focus goes into the drawer, and back to the card that opened it when it closes.
  useEffect(() => {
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

  async function importFootage(args: { still?: string; clip?: string }) {
    setImportError(null);
    const ok = await op("import_take", { shotId: shot.id, ...args });
    if (!ok) setImportError(t("board.editor.importFailed", { defaultValue: "That file could not be imported." }));
    // The button that ran the import may be gone now: keep the focus (and Escape) in the drawer.
    if (!root.current?.contains(document.activeElement)) root.current?.focus();
  }

  async function importPath(path: string) {
    const kind = importKindOf(path);
    if (!kind) {
      setImportError(t("board.editor.importKind", { defaultValue: "Pick an image (png, jpg, webp) or a video (mp4, mov, webm)." }));
      return;
    }
    if (shot.status === "missing") {
      setImportError(null);
      await op("relink", { id: shot.id, path });
      return;
    }
    await importFootage(kind === "still" ? { still: path } : { clip: path });
  }

  const stillGallery = imageGallery.filter((item) => item.imagePath).slice(0, GALLERY_LIMIT);
  const clipGallery = videoGallery.filter((item) => item.videoPath).slice(0, GALLERY_LIMIT);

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
        <h3 id="shot-editor-title">{t("board.editor.title", { defaultValue: "Shot {n}", n: number })}</h3>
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
          <span className="eyebrow">{t("board.editor.stillPrompt", { defaultValue: "Still prompt" })}</span>
          <textarea className="text-area" rows={4} maxLength={4000} value={draft.stillPrompt} onChange={(e) => set("stillPrompt", e.target.value)} />
        </label>
        <label className="control-stack">
          <span className="eyebrow">{t("board.editor.motionPrompt", { defaultValue: "Motion prompt" })}</span>
          <textarea className="text-area" rows={3} maxLength={4000} value={draft.motionPrompt} onChange={(e) => set("motionPrompt", e.target.value)} />
        </label>

        <div className="shot-editor__grid">
          <label className="control-stack">
            <span className="eyebrow">{t("board.editor.startFrom", { defaultValue: "Start from" })}</span>
            <select className="text-input" value={draft.startFrom} onChange={(e) => set("startFrom", e.target.value as ShotDraft["startFrom"])}>
              <option value="generate">{t("board.editor.startFromGenerate", { defaultValue: "A new still" })}</option>
              <option value="upload">{t("board.editor.startFromUpload", { defaultValue: "My image" })}</option>
              <option value="previous-shot">{t("board.editor.startFromPrevious", { defaultValue: "Last frame of the previous shot" })}</option>
              <option value="text">{t("board.editor.startFromText", { defaultValue: "Text only (no picture)" })}</option>
            </select>
          </label>
          <label className="control-stack">
            <span className="eyebrow">{t("board.editor.length", { defaultValue: "Length (s)" })}</span>
            <input ref={lengthInput} className="text-input" type="number" min={0.5} max={60} step={0.5} value={draft.seconds} onChange={(e) => set("seconds", e.target.value)} />
          </label>
          <label className="control-stack">
            <span className="eyebrow">{t("board.editor.seed", { defaultValue: "Seed" })}</span>
            <input
              className="text-input"
              type="number"
              min={0}
              step={1}
              value={draft.seed}
              placeholder={t("board.editor.seedRandom", { defaultValue: "Random" })}
              onChange={(e) => set("seed", e.target.value)}
            />
          </label>
          <label className="control-stack">
            <span className="eyebrow">{t("board.editor.nativeSound", { defaultValue: "Shot sound level (dB)" })}</span>
            <input className="text-input" type="number" min={-60} max={12} step={1} value={draft.nativeSoundDb} onChange={(e) => set("nativeSoundDb", e.target.value)} />
          </label>
          {hasSong(project) ? (
            <label className="check-row">
              <input
                type="checkbox"
                role="switch"
                checked={clipSoundDraftOn(draft.nativeSoundDb)}
                onChange={(e) => set("nativeSoundDb", clipSoundDraftValue(e.target.checked))}
              />
              <span>
                {t("board.editor.clipSound", { defaultValue: "Let clip sound play" })}{" "}
                <span className="muted-text">
                  {clipSoundDraftOn(draft.nativeSoundDb)
                    ? t("board.editor.clipSoundOn", { defaultValue: "This clip's own sound plays over the song." })
                    : t("board.editor.clipSoundOff", { defaultValue: "Muted under the song." })}
                </span>
              </span>
            </label>
          ) : null}
          <label className="control-stack">
            <span className="eyebrow">{t("board.editor.trimIn", { defaultValue: "Trim in (s)" })}</span>
            <input className="text-input" type="number" min={0} step={0.1} value={draft.trimIn} onChange={(e) => set("trimIn", e.target.value)} />
          </label>
          <label className="control-stack">
            <span className="eyebrow">{t("board.editor.trimOut", { defaultValue: "Trim out (s)" })}</span>
            <input
              className="text-input"
              type="number"
              min={0}
              step={0.1}
              value={draft.trimOut}
              placeholder={t("board.editor.trimOutEnd", { defaultValue: "End of take" })}
              onChange={(e) => set("trimOut", e.target.value)}
            />
          </label>
          <label className="control-stack">
            <span className="eyebrow">{t("board.editor.speed", { defaultValue: "Speed" })}</span>
            <input className="text-input" type="number" min={0.25} max={4} step={0.25} value={draft.speed} onChange={(e) => set("speed", e.target.value)} />
          </label>
        </div>

        <fieldset className="shot-editor__refs">
          <legend className="eyebrow">{t("board.editor.references", { defaultValue: "References" })}</legend>
          {references.length === 0 ? (
            <p className="muted-text">
              {t("board.editor.noCast", { defaultValue: "No cast in this project. That is fine: a shot can stand alone. Add characters or places on the Cast tab to keep a look." })}
            </p>
          ) : (
            <>
              {characters.length > 0 ? (
                <p className="muted-text">
                  {inShot.length > 0
                    ? t("board.editor.castInShot", { defaultValue: "In this shot: {names}", names: inShot.map((c) => c.name || c.id).join(", ") })
                    : t("board.editor.castNone", { defaultValue: "No character in this shot." })}
                </p>
              ) : null}
              {references.map((reference) =>
                isInEveryShot(reference) ? (
                  <div key={reference.id} className="shot-editor__every">
                    <span>
                      {reference.name || reference.id}{" "}
                      <span className="badge subtle">{t("board.editor.castEveryShot", { defaultValue: "In every shot" })}</span>
                    </span>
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
                  <label key={reference.id} className="check-row">
                    <input
                      type="checkbox"
                      checked={draft.referenceImages.includes(reference.id)}
                      onChange={() => set("referenceImages", toggleReference(draft.referenceImages, reference.id))}
                    />
                    {reference.name || reference.id}
                  </label>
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

        <fieldset className="shot-editor__refs shot-editor__end">
          <legend className="eyebrow">{t("board.editor.endFrame", { defaultValue: "End frame" })}</legend>
          <p className="muted-text">
            {t("board.editor.endFrameHint", {
              defaultValue: "The picture the clip should finish on. Only LTX-2 video models use it; the others will ask you to remove it.",
            })}
          </p>
          {shot.endImage ? (
            <ProjectImage
              projectId={project.id}
              rel={shot.endImage}
              version={shot.endImage}
              className="shot-editor__end-thumb"
              alt={t("board.editor.endFrameAlt", { defaultValue: "End frame of shot {number}", number })}
              thumb={256}
            />
          ) : null}
          <div className="shot-editor__actions">
            <button type="button" className="secondary-button" disabled={busy || batchRunning} onClick={() => setPickingEnd(true)}>
              {shot.endImage
                ? t("board.editor.endFrameChange", { defaultValue: "Change end frame" })
                : t("board.editor.endFramePick", { defaultValue: "Choose end frame" })}
            </button>
            {shot.endImage ? (
              <button
                type="button"
                className="secondary-button"
                disabled={busy || batchRunning}
                onClick={() => void op("set_end_image", { shotId: shot.id, image: "" })}
              >
                {t("board.editor.endFrameRemove", { defaultValue: "Remove end frame" })}
              </button>
            ) : null}
          </div>
        </fieldset>
        {pickingEnd ? (
          <ReferenceImagePicker
            title={t("board.editor.endFramePickerTitle", { defaultValue: "End frame for shot {number}", number })}
            project={project}
            imageGallery={imageGallery}
            room={1}
            onPick={(source) => op("set_end_image", { shotId: shot.id, image: source })}
            onClose={() => setPickingEnd(false)}
          />
        ) : null}

        <ShotVocalFields project={project} shot={shot} disabled={busy || batchRunning} op={op} />

        <div className="shot-editor__actions">
          <button type="button" className="primary-button" disabled={!dirty || busy} onClick={() => void save()}>
            {t("board.editor.save", { defaultValue: "Save changes" })}
          </button>
          <button type="button" className="secondary-button" disabled={!dirty} onClick={() => setDraft(draftFromShot(shot))}>
            {t("board.editor.revert", { defaultValue: "Revert" })}
          </button>
        </div>

        <section className="shot-editor__import">
          <h4>{t("board.shot.menu.import", { defaultValue: "Import footage" })}</h4>
          <p className="muted-text">
            {shot.status === "missing"
              ? t("board.editor.relinkHint", { defaultValue: "Point the missing take at a new file." })
              : t("board.editor.importHint", { defaultValue: "Adds a new take from a file or from your galleries. Nothing is overwritten." })}
          </p>
          <PathField
            label={t("board.editor.importFile", { defaultValue: "Image or video file" })}
            buttonLabel={
              shot.status === "missing"
                ? t("board.shot.relink", { defaultValue: "Relink" })
                : t("board.editor.import", { defaultValue: "Import" })
            }
            extensions={["png", "jpg", "jpeg", "webp", "mp4", "mov", "m4v", "webm"]}
            disabled={busy}
            onSubmit={(path) => void importPath(path)}
          />
          {stillGallery.length > 0 ? (
            <div className="shot-editor__gallery">
              <span className="eyebrow">{t("board.editor.fromImageGallery", { defaultValue: "From the Image Gallery" })}</span>
              <div className="input-image-gallery">
                {stillGallery.map((item) => (
                  <button
                    key={item.artifactId}
                    type="button"
                    className="input-image-choice"
                    title={item.prompt}
                    disabled={busy}
                    onClick={() => void importFootage({ still: item.imagePath as string })}
                  >
                    <img src={item.previewUrl} alt={item.prompt} className="input-image-thumb" />
                  </button>
                ))}
              </div>
            </div>
          ) : null}
          {clipGallery.length > 0 ? (
            <div className="shot-editor__gallery">
              <span className="eyebrow">{t("board.editor.fromVideoGallery", { defaultValue: "From the Video Gallery" })}</span>
              <ul className="shot-editor__clips">
                {clipGallery.map((item) => (
                  <li key={item.artifactId}>
                    <span className="shot-editor__clip-name" title={item.prompt}>{item.prompt || item.modelName}</span>
                    <button
                      type="button"
                      className="secondary-button"
                      disabled={busy}
                      onClick={() => void importFootage({ clip: item.videoPath as string })}
                    >
                      {t("board.editor.useClip", { defaultValue: "Use as clip" })}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
          {importError ? <p className="error-text">{importError}</p> : null}
        </section>
      </div>

      <div className="drawer__foot">
        {redoClip || redoStill ? (
          <div className="shot-editor__redo" role="group" aria-label={t("board.remake.label", { defaultValue: "Redo one half of the take" })}>
            {redoClip ? (
              <button
                type="button"
                className="secondary-button"
                disabled={blocked || modelsMissingReason(estimates["redo-clip"]) !== null}
                title={blockedTitle ?? modelsMissingReason(estimates["redo-clip"]) ?? t("board.remake.clipTitle", { defaultValue: "A new take that keeps this still and makes a new clip with a new seed." })}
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
                title={blockedTitle ?? modelsMissingReason(estimates["redo-still"]) ?? t("board.remake.stillTitle", { defaultValue: "A new still with a new seed. The clip stays until you redo it, and the shot shows it is behind." })}
                onClick={() => onRedo?.("redo-still", shot.id)}
              >
                {redoLabel("redo-still")}
              </button>
            ) : null}
          </div>
        ) : null}
        <RunEstimateStrip
          compactUnknown
          seconds={make?.seconds ?? null}
          peakGb={make?.peakGb ?? null}
          totalGb={make?.totalGb ?? null}
          diskMb={make?.diskMb ?? null}
          basis={make?.basis ?? null}
          risk={memoryRisk(make?.peakGb ?? null, make?.totalGb ?? null, "safe")}
          action={
            <button
              type="button"
              className="primary-button"
              disabled={blocked || makeNoModel !== null}
              title={blockedTitle ?? makeNoModel ?? undefined}
              onClick={() => onMake(shot.id)}
            >
              {t("board.makeOne", { defaultValue: "Make this shot" })}
            </button>
          }
        />
        {makeNoModel ? <p className="muted-text" role="note">{makeNoModel}</p> : null}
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
