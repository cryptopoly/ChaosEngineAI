/**
 * The Mixer's export strip (UX spec D.6): shape presets with the pixels they give, the AI-label options
 * (D-34), the loudness target, the caption and stem switches, the run estimate with the Export button,
 * render progress, a resume card for an interrupted export, the result card of the last export with the
 * files written next to it, and the export for an editor (OpenTimelineIO).
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { LiveProgress, type LiveProgressPhase } from "../../../components/LiveProgress";
import { RunEstimateStrip } from "../../../components/RunEstimateStrip";
import type {
  GenerationProgressSnapshot,
  StoryboardExportPreset,
  StoryboardProject,
  StoryboardRenderJob,
  StoryboardUpscale,
} from "../../../types";
import { UPSCALES, upscaleSize } from "../formatLogic";
import {
  EXPORT_PRESET_ORDER,
  LOUDNESS_SUGGESTED,
  RENDER_PHASES,
  aiLabelState,
  captionsExportPatch,
  exportSize,
  fileNameOf,
  formatBytes,
  parseLoudness,
  renderPercent,
  renderPhase,
  resumeProgress,
  type CaptionsExportChange,
  type RenderPhaseId,
} from "./mixerLogic";
import { formatTimecode } from "./timelineGeometry";
import { FilmList } from "../FilmList";
import { UPSCALE_METHODS, upscaleMethodNote, type UpscaleMethod } from "./upscaleMethod";
import "../exportCheck.css";
import type { SaveResult } from "../unsavedText";
import { useUnsavedText } from "../useUnsavedText";

// ---- AI label ----
export interface AiLabelNoticeProps {
  metadata: boolean;
  /** A cloned voice is in the project: the tag cannot be turned off. */
  forced: boolean;
  disabled?: boolean;
  onChange: (change: { metadata?: boolean }) => void;
}

export function AiLabelNotice({ metadata, forced, disabled, onChange }: AiLabelNoticeProps) {
  const { t } = useTranslation("studio");
  return (
    <fieldset className="ai-label-notice">
      <legend className="eyebrow">{t("aiLabel.title", { defaultValue: "AI label" })}</legend>
      <label
        className="check-row"
        title={t("aiLabel.metadataTitle", {
          defaultValue: "A machine-readable tag in the MP4 metadata. It holds no prompts or folder names.",
        })}
      >
        <input
          type="checkbox"
          role="switch"
          checked={metadata}
          disabled={disabled || forced}
          onChange={(event) => onChange({ metadata: event.target.checked })}
        />
        {t("aiLabel.metadata", { defaultValue: "Add a machine-readable AI tag" })}
      </label>
      {forced ? (
        <p className="muted-text ai-label-notice__reason">
          {t("aiLabel.forced", { defaultValue: "This project uses a cloned voice, so the AI tag is always written." })}
        </p>
      ) : null}
    </fieldset>
  );
}

// ---- render progress ----
const PHASE_SHARE: Record<RenderPhaseId, number> = { normalise: 0.4, join: 0.2, mix: 0.15, encode: 0.25 };

export interface RenderProgressProps {
  job: StoryboardRenderJob;
  startedAt: number;
  /** Length of the film, to size the phase estimates. */
  filmSeconds: number;
  title: string;
}

export function RenderProgress({ job, startedAt, filmSeconds, title }: RenderProgressProps) {
  const { t } = useTranslation("studio");
  const labels: Record<RenderPhaseId, string> = {
    normalise: t("mixer.export.phase.normalise", { defaultValue: "Normalise shots" }),
    join: t("mixer.export.phase.join", { defaultValue: "Join" }),
    mix: t("mixer.export.phase.mix", { defaultValue: "Mix sound" }),
    encode: t("mixer.export.phase.encode", { defaultValue: "Encode" }),
  };
  const total = Math.max(8, filmSeconds * (job.preview ? 0.6 : 1.5));
  const phases: LiveProgressPhase[] = RENDER_PHASES.map((id) => ({ id, label: labels[id], estimatedSeconds: total * PHASE_SHARE[id] }));
  const phase = renderPhase(job.message);
  // The assembler reports its own stages, not the Studios' ones: the snapshot carries our phase ids.
  const snapshot = {
    kind: "video",
    active: true,
    phase: phase as unknown as GenerationProgressSnapshot["phase"],
    message: `${renderPercent(job)} %`,
    step: 0,
    totalSteps: 0,
    startedAt: startedAt / 1000,
    updatedAt: Date.now() / 1000,
    elapsedSeconds: (Date.now() - startedAt) / 1000,
    runLabel: null,
  } satisfies GenerationProgressSnapshot;
  return <LiveProgress title={title} accent="storyboard" phases={phases} startedAt={startedAt} realProgress={snapshot} />;
}

// ---- resume ----
function ResumeCard({ job, disabled, onResume }: { job: StoryboardRenderJob; disabled: boolean; onResume: () => void }) {
  const { t } = useTranslation("studio");
  const progress = resumeProgress(job);
  if (!progress) return null;
  const [ready, total] = progress;
  return (
    <div className="callout export-panel__resume" role="status">
      <p>
        {job.state === "interrupted"
          ? t("mixer.export.interrupted", { defaultValue: "The export was interrupted." })
          : t("mixer.export.stopped", { defaultValue: "The export did not finish." })}{" "}
        {t("mixer.export.resumeNote", {
          defaultValue: "{ready} of {total} shots are already done and will be reused.",
          ready,
          total,
        })}
      </p>
      <button type="button" className="primary-button" disabled={disabled} onClick={onResume}>
        {t("mixer.export.resume", { defaultValue: "Resume export" })}
      </button>
    </div>
  );
}

// ---- loudness ----
function LoudnessField({ value, disabled, onCommit }: { value: number | null; disabled: boolean; onCommit: (lufs: number | null) => SaveResult }) {
  const { t } = useTranslation("studio");
  const [text, setText] = useState(value == null ? "" : String(value));
  useEffect(() => setText(value == null ? "" : String(value)), [value]);
  const unsaved = useUnsavedText("export:loudness", {
    text,
    dirty: text !== (value == null ? "" : String(value)),
    send: (typed) => onCommit(typed === "" ? null : Number(typed)),
    restore: setText,
  });
  const commit = () => {
    const parsed = parseLoudness(text);
    if (parsed === undefined) {
      setText(value == null ? "" : String(value));
      return;
    }
    setText(parsed == null ? "" : String(parsed));
    if (parsed !== value) unsaved.save(parsed == null ? "" : String(parsed));
  };
  return (
    <>
      <label className="export-panel__loudness">
        <span className="eyebrow">{t("mixer.export.loudness", { defaultValue: "Loudness target" })}</span>
        <span className="clip-inspector__number">
          <input
            className="text-input"
            type="number"
            min={-40}
            max={-5}
            step={0.5}
            value={text}
            disabled={disabled}
            placeholder={t("mixer.export.loudnessOff", { defaultValue: "Off" })}
            onChange={(event) => setText(event.target.value)}
            onBlur={commit}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                commit();
              }
            }}
          />
          <span aria-hidden="true">LUFS</span>
        </span>
        <span className="muted-text export-panel__hint">
          {t("mixer.export.loudnessHint", {
            defaultValue: "{target} LUFS suits web video. Empty leaves the mix as it is.",
            target: LOUDNESS_SUGGESTED,
          })}
        </span>
      </label>
      {unsaved.notice}
    </>
  );
}

// ---- the panel ----
export interface ExportResult {
  job: StoryboardRenderJob;
  bytes: number | null;
}

/** The state of the "for an editor" (.otio) export. */
export interface EditorExportState {
  busy: boolean;
  file: string | null;
  warnings: string[];
  error: string | null;
}

export interface ExportPanelProps {
  project: StoryboardProject;
  filmSeconds: number;
  /** Nothing to export: no shot has a playable clip. */
  empty: boolean;
  /** A render of either kind is running. */
  rendering: boolean;
  /** The running job, when it is an export. */
  exportJob: StoryboardRenderJob | null;
  startedAt: number;
  result: ExportResult | null;
  disabled: boolean;
  revealLabel: string;
  /** The path was just copied. */
  copied: boolean;
  onPreset: (preset: StoryboardExportPreset) => void;
  onUpscale: (upscale: StoryboardUpscale) => void;
  /** How the film is scaled up: "fast" is the AI upscaler (the Upscale add-on), "lanczos" the standard stretch. */
  upscaleMethod?: UpscaleMethod;
  onUpscaleMethod?: (method: UpscaleMethod) => void;
  /** Whether the Upscale add-on is installed; null while unknown. */
  upscaleAddonInstalled?: boolean | null;
  /** Opens the Upscale tab (where the add-on is installed). */
  onOpenUpscaleTab?: () => void;
  /** Worth-fixing items are open: the Export button says "Export anyway". */
  exportAnyway?: boolean;
  /** The reason shown under a disabled Export button when the check stops it (the backend's sentence). */
  emptyReason?: string | null;
  onAiLabel: (change: { metadata?: boolean }) => void;
  onLoudness: (lufs: number | null) => SaveResult;
  onExport: () => void;
  onCaptionOptions: (change: CaptionsExportChange) => void;
  editor: EditorExportState;
  onEditorExport: () => void;
  onCancel: () => void;
  onReveal: (file: string) => void;
  onCopyPath: (file: string) => void;
}

export function ExportPanel(props: ExportPanelProps) {
  const { project, filmSeconds, empty, rendering, exportJob, startedAt, result, disabled } = props;
  const { t } = useTranslation("studio");
  const preset = project.defaults.exportPreset;
  const size = exportSize(project.defaults, preset);
  const ai = aiLabelState(project);
  const names: Record<StoryboardExportPreset, string> = {
    "16:9": t("mixer.export.preset.landscape", { defaultValue: "16:9" }),
    "9:16": t("mixer.export.preset.portrait", { defaultValue: "9:16" }),
    "1:1": t("mixer.export.preset.square", { defaultValue: "1:1" }),
  };
  const upscale = project.export.upscale;
  const target = upscaleSize(preset, upscale, size);
  const upscaleNames: Record<StoryboardUpscale, string> = {
    none: t("mixer.export.upscaleNone", { defaultValue: "Same size" }),
    "1440p": t("mixer.export.upscale1440", { defaultValue: "1440p" }),
    "2160p": t("mixer.export.upscale2160", { defaultValue: "2160p (4K)" }),
  };
  const running = exportJob?.state === "running";
  const method = props.upscaleMethod ?? "lanczos";
  const methodNote = upscaleMethodNote(upscale, method, props.upscaleAddonInstalled ?? null);
  const methodNames: Record<UpscaleMethod, string> = {
    fast: t("mixer.export.methodSharp", { defaultValue: "Sharper (AI, needs the Upscale add-on)" }),
    lanczos: t("mixer.export.methodStandard", { defaultValue: "Standard stretch" }),
  };

  return (
    <section className="export-panel" aria-label={t("mixer.export.title", { defaultValue: "Export" })}>
      <div className="export-panel__row">
        <div className="export-panel__shapes">
          <span className="eyebrow">{t("mixer.export.aspect", { defaultValue: "Aspect ratio" })}</span>
          <div className="preset-row" role="radiogroup" aria-label={t("mixer.export.aspect", { defaultValue: "Aspect ratio" })}>
            {EXPORT_PRESET_ORDER.map((id) => (
              <button
                key={id}
                type="button"
                role="radio"
                aria-checked={preset === id}
                className={`preset-pill${preset === id ? " active" : ""}`}
                disabled={disabled || rendering}
                onClick={() => preset !== id && props.onPreset(id)}
              >
                {names[id]}
              </button>
            ))}
          </div>
          <p className="muted-text export-panel__hint">
            {t("mixer.export.pixels", { defaultValue: "{width} × {height} px.", width: size.width, height: size.height })}{" "}
            {t("mixer.export.reframeNote", { defaultValue: "Reframed at export; shots are not regenerated." })}
          </p>
          <span className="eyebrow">{t("mixer.export.upscale", { defaultValue: "Upscale" })}</span>
          <div className="preset-row" role="radiogroup" aria-label={t("mixer.export.upscale", { defaultValue: "Upscale" })}>
            {UPSCALES.map((id) => (
              <button
                key={id}
                type="button"
                role="radio"
                aria-checked={upscale === id}
                className={`preset-pill${upscale === id ? " active" : ""}`}
                disabled={disabled || rendering}
                onClick={() => upscale !== id && props.onUpscale(id)}
              >
                {upscaleNames[id]}
              </button>
            ))}
          </div>
          {upscale !== "none" && props.onUpscaleMethod ? (
            <>
              <span className="eyebrow">{t("mixer.export.method", { defaultValue: "How to scale up" })}</span>
              <div className="preset-row" role="radiogroup" aria-label={t("mixer.export.method", { defaultValue: "How to scale up" })}>
                {UPSCALE_METHODS.map((id) => (
                  <button
                    key={id}
                    type="button"
                    role="radio"
                    aria-checked={method === id}
                    className={`preset-pill${method === id ? " active" : ""}`}
                    disabled={disabled || rendering}
                    onClick={() => method !== id && props.onUpscaleMethod?.(id)}
                  >
                    {methodNames[id]}
                  </button>
                ))}
              </div>
              {methodNote === "needs-addon" ? (
                <p className="muted-text export-method__note" role="status">
                  <span>
                    {t("mixer.export.methodNeedsAddon", {
                      defaultValue: "The Upscale add-on is not installed, so the export will not start with this choice. Install it, or pick Standard stretch.",
                    })}
                  </span>
                  {props.onOpenUpscaleTab ? (
                    <button type="button" className="secondary-button" onClick={props.onOpenUpscaleTab}>
                      {t("mixer.export.methodOpenUpscale", { defaultValue: "Open the Upscale tab" })}
                    </button>
                  ) : null}
                </p>
              ) : null}
            </>
          ) : null}
          {upscale !== "none" ? (
            <p className="muted-text export-panel__hint">
              {target
                ? t("mixer.export.upscaleNote", {
                    defaultValue: "Upscaled from {fromWidth} × {fromHeight} to {width} × {height} at export. It adds pixels, not detail.",
                    fromWidth: size.width, fromHeight: size.height, width: target.width, height: target.height,
                  })
                : t("mixer.export.upscaleSame", { defaultValue: "The film is already this size or larger, so nothing is upscaled." })}
            </p>
          ) : null}
        </div>
        <LoudnessField value={project.export.loudnessLufs} disabled={disabled || rendering} onCommit={props.onLoudness} />
      </div>

      <div className="export-panel__options">
        <AiLabelNotice
          metadata={ai.metadata}
          forced={ai.forced}
          disabled={disabled || rendering}
          onChange={props.onAiLabel}
        />
        <fieldset className="export-panel__captions" disabled={disabled || rendering}>
          <legend className="eyebrow">{t("mixer.captions.label", { defaultValue: "Captions" })}</legend>
          <label className="check-row">
            <input
              type="checkbox"
              checked={project.export.captionsSrt}
              onChange={(event) => props.onCaptionOptions({ srt: event.target.checked })}
            />{" "}
            {t("mixer.captions.srt", { defaultValue: "SRT file" })}
          </label>
          <label className="check-row">
            <input
              type="checkbox"
              checked={project.export.captionsBurn}
              onChange={(event) => props.onCaptionOptions({ burn: event.target.checked })}
            />{" "}
            {t("mixer.captions.burnIn", { defaultValue: "Burn in" })}
          </label>
        </fieldset>
        <fieldset className="export-panel__more" disabled={disabled || rendering}>
          <legend className="eyebrow">{t("mixer.export.more", { defaultValue: "More" })}</legend>
          <label className="check-row">
            <input
              type="checkbox"
              checked={project.export.stems}
              onChange={(event) => props.onCaptionOptions({ stems: event.target.checked })}
            />{" "}
            {t("mixer.export.stems", { defaultValue: "Audio lanes as separate files" })}
          </label>
        </fieldset>
      </div>

      <RunEstimateStrip
          compactUnknown
        seconds={null}
        peakGb={null}
        totalGb={null}
        diskMb={null}
        basis={null}
        risk="safe"
        action={
          running ? (
            <button type="button" className="secondary-button" onClick={props.onCancel}>
              {t("mixer.export.cancel", { defaultValue: "Cancel export" })}
            </button>
          ) : (
            <button
              type="button"
              className="primary-button"
              disabled={disabled || rendering || empty}
              aria-describedby={empty || rendering ? "export-why" : undefined}
              onClick={props.onExport}
            >
              {props.exportAnyway
                ? t("mixer.export.anyway", { defaultValue: "Export anyway" })
                : t("mixer.export.button", { defaultValue: "Export MP4" })}
            </button>
          )
        }
      />
      {!running && (empty || rendering) ? (
        <p id="export-why" className="muted-text export-panel__why">
          {empty
            ? (props.emptyReason ?? t("mixer.export.whyEmpty", { defaultValue: "Nothing to export yet: no shot has a clip. Make clips on the Storyboard tab." }))
            : t("mixer.export.whyBusy", { defaultValue: "A render is running. Export starts once it ends or you cancel it." })}
        </p>
      ) : null}

      {exportJob && running ? (
        <RenderProgress
          job={exportJob}
          startedAt={startedAt}
          filmSeconds={filmSeconds}
          title={t("mixer.export.exporting", { defaultValue: "Exporting…" })}
        />
      ) : null}

      {exportJob?.state === "failed" ? (
        <div className="callout error export-panel__failed" role="alert">
          <p>{t("mixer.export.failedShort", { defaultValue: "Export failed. Nothing was written." })}</p>
          {exportJob.error ? (
            <details>
              <summary>{t("mixer.export.details", { defaultValue: "Technical details" })}</summary>
              <p className="muted-text">{exportJob.error}</p>
            </details>
          ) : null}
          <button type="button" className="secondary-button" disabled={disabled || rendering || empty} onClick={props.onExport}>
            {t("mixer.export.retry", { defaultValue: "Retry" })}
          </button>
        </div>
      ) : null}
      {exportJob && resumeProgress(exportJob) ? <ResumeCard job={exportJob} disabled={disabled || rendering || empty} onResume={props.onExport} /> : null}
      {exportJob?.state === "cancelled" && !resumeProgress(exportJob) ? (
        <p className="muted-text">{t("mixer.export.cancelled", { defaultValue: "Export cancelled. Nothing was written." })}</p>
      ) : null}

      {result?.job.warnings?.length ? (
        <ul className="muted-text export-panel__warnings">
          {result.job.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      ) : null}

      {result?.job.file ? (
        <div className="export-panel__result" role="status">
          <p className="export-panel__done">
            {t("mixer.export.done", {
              defaultValue: "Exported · {size} · {duration}",
              size: result.bytes != null ? formatBytes(result.bytes) : "…",
              duration: formatTimecode(filmSeconds, false),
            })}
          </p>
          <p className="muted-text export-panel__file" title={result.job.file}>{fileNameOf(result.job.file)}</p>
          <div className="export-panel__result-actions">
            <button type="button" className="secondary-button" onClick={() => props.onReveal(result.job.file as string)}>
              {props.revealLabel}
            </button>
            <button type="button" className="secondary-button" onClick={() => props.onCopyPath(result.job.file as string)}>
              {props.copied ? t("mixer.export.copiedShort", { defaultValue: "Copied" }) : t("mixer.export.copyPath", { defaultValue: "Copy path" })}
            </button>
          </div>
          {result.job.extras?.length ? (
            <ul className="export-panel__extras" aria-label={t("mixer.export.extras", { defaultValue: "Also written" })}>
              {result.job.extras.map((file) => (
                <li key={file}>
                  <span className="muted-text" title={file}>{fileNameOf(file)}</span>{" "}
                  <button type="button" className="secondary-button" onClick={() => props.onReveal(file)}>
                    {props.revealLabel}
                  </button>
                </li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}

      <div className="export-panel__editor">
        <button type="button" className="secondary-button" disabled={disabled || empty || props.editor.busy} onClick={props.onEditorExport}>
          {t("mixer.export.editor", { defaultValue: "Export for an editor (.otio)" })}
        </button>
        <p className="muted-text">
          {t("mixer.export.editorNote", { defaultValue: "Opens in DaVinci Resolve or Premiere with the project's media linked on this computer." })}
        </p>
        {props.editor.file ? (
          <p className="muted-text" role="status">
            {fileNameOf(props.editor.file)}{" "}
            <button type="button" className="secondary-button" onClick={() => props.onReveal(props.editor.file as string)}>
              {props.revealLabel}
            </button>
          </p>
        ) : null}
        {props.editor.warnings.length ? (
          <ul className="muted-text">
            {props.editor.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        ) : null}
        {props.editor.error ? <p className="callout error" role="alert">{props.editor.error}</p> : null}
      </div>
      <FilmList projectId={project.id} version={result?.job?.file ?? null} revealLabel={props.revealLabel} onReveal={props.onReveal} />
    </section>
  );
}
