/**
 * The Export tab's panel (UX spec D.6, D0178; B1533 m11: the settings before the button that uses them): the settings
 * (`ExportSettings.tsx`: shape, upscale, loudness), the brand cards the tab passes in and "Captions and extras"; then
 * the run estimate with the Export button, render progress, a resume card for an interrupted export and the result
 * card of the last export with the files written next to it; the export for an editor (OpenTimelineIO) and the films
 * list.
 */
import type { ReactNode } from "react";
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
import {
  RENDER_PHASES,
  fileNameOf,
  renderPercent,
  renderPhase,
  resumeProgress,
  type CaptionsExportChange,
  type RenderPhaseId,
} from "./mixerLogic";
import { formatBytes } from "../../../utils/format";
import { formatTimecode } from "./timelineGeometry";
import { FilmList } from "../FilmList";
import type { UpscaleMethod } from "./upscaleMethod";
import "../exportCheck.css";
import type { SaveResult } from "../unsavedText";
import { ExportExtras, ExportFormatSettings } from "./ExportSettings";
import { useLeadHold } from "../lead/LeadHold";

// The AI label and the settings live in `ExportSettings.tsx`; the label is re-exported for existing imports.
export { AiLabelNotice } from "./ExportSettings";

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

// ---- the panel ----
export interface ExportResult {
  job: StoryboardRenderJob;
  bytes: number | null;
  /** The film changed since this file was written (B1548): its key no longer matches the film's. */
  changed?: boolean;
}

/** B1548: the film an export wrote differs from the film now (both keys known and not the same). */
export function filmChangedSince(job: Pick<StoryboardRenderJob, "filmKey">, filmKey: string | null | undefined): boolean {
  return Boolean(job.filmKey && filmKey && job.filmKey !== filmKey);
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
  /** "Play film", beside Export MP4: watch, then export (STUDIO-22). */
  play?: React.ReactNode;
  /** The project bundle, at the panel's foot so every way out of the film is in one card (STUDIO-21). */
  bundle?: React.ReactNode;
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
  /** The brand cards group, shown under the settings. */
  brand?: ReactNode;
}

export function ExportPanel(props: ExportPanelProps) {
  const { project, filmSeconds, empty, exportJob, startedAt, result, disabled } = props;
  // The lead's render counts as a render running (D0230): Export waits, with the lead's own sentence as the reason.
  const hold = useLeadHold();
  const rendering = props.rendering || hold !== null;
  const { t } = useTranslation("studio");
  const running = exportJob?.state === "running";

  return (
    <section className="export-panel" aria-labelledby="export-panel-title">
      <h3 id="export-panel-title" className="export-panel__title">{t("mixer.export.title", { defaultValue: "Export" })}</h3>
      {/* The settings first, then the Export button that uses them (B1533 m11). */}
      <ExportFormatSettings
        project={project}
        disabled={disabled || rendering}
        onPreset={props.onPreset}
        onUpscale={props.onUpscale}
        upscaleMethod={props.upscaleMethod}
        onUpscaleMethod={props.onUpscaleMethod}
        upscaleAddonInstalled={props.upscaleAddonInstalled}
        onOpenUpscaleTab={props.onOpenUpscaleTab}
        onLoudness={props.onLoudness}
      />
      {props.brand}
      <ExportExtras project={project} disabled={disabled || rendering} onAiLabel={props.onAiLabel} onCaptionOptions={props.onCaptionOptions} />
      {/* An export's time is not known before or after a run, so the strip holds only the buttons (ST-19). */}
      <RunEstimateStrip
        hideUnknown
        seconds={null}
        peakGb={null}
        totalGb={null}
        diskMb={null}
        basis={null}
        risk="safe"
        action={
          <>
          {running ? null : props.play}
          {running ? (
            <button type="button" className="secondary-button" onClick={props.onCancel}>
              {t("mixer.export.cancel", { defaultValue: "Cancel export" })}
            </button>
          ) : (
            <button
              type="button"
              data-starts-work=""
              className="primary-button"
              disabled={disabled || rendering || empty}
              aria-describedby={empty || rendering ? "export-why" : undefined}
              onClick={props.onExport}
            >
              {props.exportAnyway
                ? t("mixer.export.anyway", { defaultValue: "Export anyway" })
                : t("mixer.export.button", { defaultValue: "Export MP4" })}
            </button>
          )}
          </>
        }
      />
      {!running && (empty || rendering) ? (
        <p id="export-why" className="muted-text export-panel__why">
          {empty
            ? (props.emptyReason ?? t("mixer.export.whyEmpty", { defaultValue: "Nothing to export yet: no shot has a clip. Make clips on the Clips step." }))
            : hold
              ? t("mixer.export.whyLead", { defaultValue: "Export is off until the lead is done." })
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
              duration: formatTimecode(result.job.filmSeconds ?? filmSeconds, false),
            })}
          </p>
          {result.changed ? (
            <p className="muted-text export-panel__changed" data-film-changed="">
              {t("mixer.export.changed", { defaultValue: "The film changed since this export. Export again to include the changes." })}
            </p>
          ) : null}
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
      {props.bundle}
    </section>
  );
}
