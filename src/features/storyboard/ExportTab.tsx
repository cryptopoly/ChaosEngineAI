/**
 * The Export step of a project (D-65, studio flow WP7): "Check" first (one list with its fixes, from
 * `flow/export/exportCheckLogic.ts`), then the panel (D0178): the Export button, the render and its result, the settings, the
 * brand cards and "Captions and extras" as closed groups, the export for an editor and the films list; last the
 * project bundle. The panel itself is the one the Mixer used to hold.
 */
import { isTauri } from "@tauri-apps/api/core";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { exportStoryboardOtio, fetchStoryboardFileSize } from "../../api";
import { takeSongLinesOut } from "../../api/storyboard";
import type { StoryboardExportPreset, StoryboardGuide, StoryboardProject, StoryboardTimeline } from "../../types";
import { ExportPanel, filmChangedSince, type EditorExportState, type ExportResult } from "./mixer/ExportPanel";
import {
  aiLabelPatch,
  canRender,
  captionsExportPatch,
  hasClonedVoice,
  isRenderRunning,
  presetPatch,
  exportSize,
  exportedSeconds,
  filmCaptionCount,
  previewIsStale,
  readRenderedRevision,
} from "./mixer/mixerLogic";
import { formatBytes } from "../../utils/format";
import { upscaleSize } from "./formatLogic";
import { exportAllowed, exportAnyway, localLines, stopReason, type ReadinessFix } from "./exportReadiness";
import { ExportCheck } from "./flow/export/ExportCheck";
import { checkList, flowLines } from "./flow/export/exportCheckLogic";
import { useFullSizeTime } from "./flow/export/useFullSizeTime";
import { useExportGuide, useUpscaleAddon } from "./useExportChecks";
import { upscaleMethodOf, upscaleMethodPatch } from "./mixer/upscaleMethod";
import { copyProjectFilePath, downloadProjectBundle, revealProjectFile } from "./projectFiles";
import { shownTab, type ProjectTabId } from "./projectRoute";
import type { UseStoryboardResult } from "./useStoryboard";
import { useStoryboardRender, type UseStoryboardRenderResult } from "./useStoryboardRender";
import { isBatchRunning } from "./storyboardLogic";
import { RoughCutButton } from "./preview/RoughCutButton";
import { BrandCardsPanel } from "./BrandCardsPanel";
import { ColourPanel } from "./colour/ColourPanel";
import { brandSeconds } from "./preview/brandCards";
import { VideoToolsPrompt } from "../videotools/VideoToolsPrompt";
import { useVideoTools } from "../videotools/useVideoTools";

export interface ExportTabProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  timeline: StoryboardTimeline;
  dataDirectory?: string;
  onTab: (tab: ProjectTabId) => void;
  /** The shell's render state, shared with the Mixer, so the last export and a running clock survive tab switches. */
  render?: UseStoryboardRenderResult;
  /** The payload's guide block, when the shell holds it; otherwise the tab reads it (`GET .../guide`) itself. */
  guide?: StoryboardGuide | null;
  /** Opens one shot's editor on the Storyboard tab; without it a shot fix opens the Storyboard. */
  onOpenShot?: (shotId: string) => void;
  /** Opens the app's Upscale tab (the add-on's install lives there); without it the note has no button. */
  onOpenUpscaleTab?: () => void;
}

export function ExportTab({ story, project, timeline, dataDirectory, onTab, render: shared, guide: givenGuide, onOpenShot, onOpenUpscaleTab }: ExportTabProps) {
  const { t } = useTranslation("studio");
  const own = useStoryboardRender(project.id, !shared, () => void story.reload());
  const render = shared ?? own;
  const videoTools = useVideoTools(true, () => render.clearError());
  const [exportBytes, setExportBytes] = useState<{ id: string; bytes: number | null } | null>(null);
  const [copied, setCopied] = useState(false);
  const [editorExport, setEditorExport] = useState<EditorExportState>({ busy: false, file: null, warnings: [], error: null });
  const [bundle, setBundle] = useState<{ busy: boolean; status: string | null; error: string | null }>({ busy: false, status: null, error: null });
  const [announce, setAnnounce] = useState("");

  const exportedId = render.exported?.renderId ?? null;
  const exportedFile = render.exported?.file ?? null;
  useEffect(() => {
    if (!exportedId || !exportedFile) return;
    let cancelled = false;
    fetchStoryboardFileSize(project.id, exportedFile)
      .then((bytes) => !cancelled && setExportBytes({ id: exportedId, bytes }))
      .catch(() => !cancelled && setExportBytes({ id: exportedId, bytes: null }));
    return () => {
      cancelled = true;
    };
  }, [project.id, exportedId, exportedFile]);

  async function reveal(file: string) {
    const problem = await revealProjectFile(project.id, file, dataDirectory);
    if (problem) setAnnounce(problem);
  }

  async function copyPath(file: string) {
    const fallback = await copyProjectFilePath(project.id, file, dataDirectory);
    if (fallback) {
      setAnnounce(fallback);
      return;
    }
    setCopied(true);
    setAnnounce(t("mixer.export.copied", { defaultValue: "Path copied" }));
    setTimeout(() => setCopied(false), 2000);
  }

  async function writeOtio() {
    setEditorExport({ busy: true, file: null, warnings: [], error: null });
    try {
      const done = await exportStoryboardOtio(project.id);
      setEditorExport({ busy: false, file: done.file, warnings: done.warnings, error: null });
    } catch (err) {
      setEditorExport({ busy: false, file: null, warnings: [], error: err instanceof Error ? err.message : String(err) });
    }
  }

  async function exportBundle() {
    setBundle({ busy: true, status: null, error: null });
    try {
      const done = await downloadProjectBundle(project.id);
      setBundle({
        busy: false,
        status: t("storyProjects.exported", { defaultValue: "Exported {name} · {size}", name: done.name, size: formatBytes(done.bytes) }),
        error: null,
      });
    } catch (err) {
      setBundle({ busy: false, status: null, error: err instanceof Error ? err.message : String(err) });
    }
  }

  const rendering = isRenderRunning(render.job) || render.starting;
  const exportJob = render.job && !render.job.preview ? render.job : null;
  const guide = useExportGuide(project.id, project.revision, givenGuide);
  const exportResult: ExportResult | null = render.exported
    ? {
        job: render.exported,
        bytes: exportBytes?.id === render.exported.renderId ? exportBytes.bytes : null,
        changed: filmChangedSince(render.exported, guide?.filmKey),
      }
    : null;
  const rendered = readRenderedRevision(project.id);
  const film = exportSize(project.defaults, project.defaults.exportPreset);
  const scaled = upscaleSize(project.defaults.exportPreset, project.export.upscale, film);
  const readiness = guide?.readiness ?? null;
  const method = upscaleMethodOf(project);
  const addonInstalled = useUpscaleAddon(project.export.upscale !== "none");
  const lines = checkList(
    readiness,
    flowLines(project, timeline, guide),
    localLines(project, {
      upscaledTo: scaled ? `${scaled.width} × ${scaled.height}` : null,
      method,
      previewStale: previewIsStale(rendered, project.revision),
      clonedVoice: hasClonedVoice(project),
      generated: guide?.machineGenerated ?? true,
      captions: filmCaptionCount(project, timeline),
    }),
    // A film of own files has the Editor in place of the steps the fixes name (SF-18).
  ).map((line) => (line.fix ? { ...line, fix: { ...line.fix, tab: shownTab(project, line.fix.tab) } } : line));
  const allowed = exportAllowed(readiness, canRender(timeline));
  const shotsOf = (id: "drafts" | "smaller") => lines.flatMap((line) => (line.source === "flow" && line.line.id === id ? line.line.shotIds : []));
  const fullTime = useFullSizeTime(project.id, project.revision, shotsOf("drafts"));
  const smallerTime = useFullSizeTime(project.id, project.revision, shotsOf("smaller"));
  async function makeFull(shotIds: string[]) {
    // The shots' clip size becomes full (Undo puts it back), then their clips are made again at the film's size.
    await story.op("set_clip_size", { size: "full", shotIds });
    await story.startBatch("clip", shotIds, false, false);
  }
  function songLinesOut() {
    // B1581: the song's words out of the spoken lines, their voices and the ambience off, the song's cut back.
    if (story.call) void story.call((id, revision) => takeSongLinesOut(id, { revision }));
  }
  function openFix(fix: ReadinessFix) {
    if (fix.kind === "shot" && fix.shotId && onOpenShot) onOpenShot(fix.shotId);
    else onTab(fix.tab);
  }
  const revealLabel = isTauri() ? t("mixer.export.reveal", { defaultValue: "Reveal file" }) : t("mixer.export.download", { defaultValue: "Download" });

  const bundleSection = (
    <section className="export-tab__bundle">
      <h4>{t("exportTab.bundleTitle", { defaultValue: "Project bundle" })}</h4>
      <p className="muted-text">
        {t("exportTab.bundleBody", {
          defaultValue: "One .chaosfilm file with the shots, takes, cast pictures and sound, to back up the project or open it on another computer.",
        })}
      </p>
      <button type="button" className="secondary-button" disabled={bundle.busy} onClick={() => void exportBundle()}>
        {bundle.busy
          ? t("storyProjects.exporting", { defaultValue: "Exporting…" })
          : t("storyProjects.exportBundle", { defaultValue: "Export bundle" })}
      </button>
      {bundle.status ? <p className="muted-text" role="status">{bundle.status}</p> : null}
      {bundle.error ? <p className="error-text" role="alert">{bundle.error}</p> : null}
    </section>
  );

  return (
    <div className="export-tab">
      <ExportCheck
        project={project}
        lines={lines}
        videoToolsMissing={videoTools.status?.installed === false}
        fullTime={fullTime}
        smallerTime={smallerTime}
        busy={story.busy || isBatchRunning(story.batch) || rendering}
        onFix={openFix}
        onMakeFull={(shotIds) => void makeFull(shotIds)}
        onSongLinesOut={story.call ? songLinesOut : undefined}
      />
      <VideoToolsPrompt
        status={videoTools.status}
        busy={videoTools.busy}
        percent={videoTools.percent}
        error={videoTools.error}
        forced={render.needsVideoTools}
        onInstall={() => void videoTools.install()}
        onChooseFile={(path) => void videoTools.chooseFile(path)}
        onDismissError={videoTools.clearError}
      />
      {render.error && !render.needsVideoTools ? (
        <div className="callout warning" role="alert">
          <p>{render.error}</p>
          <button type="button" className="secondary-button" onClick={render.clearError}>
            {t("storyboard.dismiss", { defaultValue: "Dismiss" })}
          </button>
        </div>
      ) : null}
      <ExportPanel
        play={<RoughCutButton project={project} timeline={timeline} quality={guide?.quality} />}
        bundle={bundleSection}
        brand={
          <>
            <BrandCardsPanel
              project={project}
              disabled={story.busy || rendering}
              onChange={(change) => story.op("edit_project", { export: change })}
            />
            <ColourPanel project={project} disabled={story.busy || rendering} onChange={(patch) => story.op("edit_project", patch)} />
          </>
        }
        project={project}
        generated={guide?.machineGenerated ?? true}
        filmSeconds={exportedSeconds(timeline) + (canRender(timeline) ? brandSeconds(project) : 0)}
        empty={!allowed}
        emptyReason={stopReason(readiness)}
        exportAnyway={exportAnyway(readiness)}
        upscaleMethod={method}
        onUpscaleMethod={(next) => void story.op("edit_project", upscaleMethodPatch(next))}
        upscaleAddonInstalled={addonInstalled}
        onOpenUpscaleTab={onOpenUpscaleTab}
        rendering={rendering}
        exportJob={exportJob}
        startedAt={render.startedAt}
        result={exportResult}
        disabled={story.busy}
        copied={copied}
        revealLabel={revealLabel}
        onPreset={(preset: StoryboardExportPreset) => void story.op("edit_project", presetPatch(preset))}
        onAiLabel={(change) => {
          const patch = aiLabelPatch(project, change);
          if (patch) void story.op("edit_project", patch);
        }}
        onUpscale={(upscale) => void story.op("edit_project", { export: { upscale } })}
        onLoudness={(lufs) => story.op("edit_project", { export: { loudnessLufs: lufs } })}
        onExport={() => void render.start(project.revision, false)}
        onCaptionOptions={(change) => {
          const patch = captionsExportPatch(change);
          if (patch) void story.op("edit_project", patch);
        }}
        editor={editorExport}
        onEditorExport={() => void writeOtio()}
        onCancel={() => void render.cancel()}
        onReveal={(file) => void reveal(file)}
        onCopyPath={(file) => void copyPath(file)}
      />

      <p className="sr-only" role="status" aria-live="polite">{announce}</p>
    </div>
  );
}
