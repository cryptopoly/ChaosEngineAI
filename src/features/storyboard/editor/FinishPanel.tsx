/**
 * The Editor's last row (D0224): the film's shape, Export MP4 with its progress and the finished file, and Save as
 * variant (a copy of this project under a new name to try another cut, sharing the same files). The export is the
 * project's ordinary render, so the Export tab shows the same film list.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { saveStoryboardVariant } from "../../../api";
import type { StoryboardExportPreset, StoryboardProject, StoryboardTimeline } from "../../../types";
import { RenderProgress } from "../mixer/ExportPanel";
import { fileNameOf, isRenderRunning } from "../mixer/mixerLogic";
import { revealProjectFile } from "../projectFiles";
import { openProjectAt } from "../projectRoute";
import type { UseStoryboardResult } from "../useStoryboard";
import type { UseStoryboardRenderResult } from "../useStoryboardRender";
import { nextVariantName } from "./editorLogic";
import { useLeadHold } from "../lead/LeadHold";

export interface FinishPanelProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  timeline: StoryboardTimeline;
  render: UseStoryboardRenderResult;
  dataDirectory?: string;
}

const SHAPES: StoryboardExportPreset[] = ["16:9", "9:16", "1:1", "4:5", "3:4"];

export function FinishPanel({ story, project, timeline, render, dataDirectory }: FinishPanelProps) {
  const { t } = useTranslation("studio");
  const [variantName, setVariantName] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const hold = useLeadHold();
  const running = isRenderRunning(render.job) || render.starting;
  const job = render.job && !render.job.preview ? render.job : null;
  const done = render.exported?.file ? render.exported : null;
  const empty = timeline.shots.filter((s) => s.ready).length === 0;
  const shapeNames: Record<StoryboardExportPreset, string> = {
    "16:9": t("editor.finish.wide", { defaultValue: "Wide 16:9" }),
    "9:16": t("editor.finish.tall", { defaultValue: "Tall 9:16 (phone)" }),
    "1:1": t("editor.finish.square", { defaultValue: "Square 1:1" }),
    "4:5": t("editor.finish.post", { defaultValue: "Portrait post 4:5" }),
    "3:4": t("editor.finish.postTaller", { defaultValue: "Taller post 3:4" }),
  };

  async function saveVariant() {
    const name = (variantName ?? "").trim();
    if (!name) return;
    setSaving(true);
    setProblem(null);
    try {
      const payload = await saveStoryboardVariant(project.id, name);
      setVariantName(null);
      openProjectAt(payload.project.id, "editor");
    } catch (err) {
      setProblem(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="editor-finish" aria-label={t("editor.finish.label", { defaultValue: "Finish" })}>
      <div className="editor-finish__row">
        <label className="control-stack editor-panel__field">
          <span className="eyebrow">{t("editor.finish.shape", { defaultValue: "Shape" })}</span>
          <select
            className="text-input"
            value={project.defaults.exportPreset}
            disabled={story.busy || running}
            onChange={(event) => void story.op("edit_project", { defaults: { exportPreset: event.target.value as StoryboardExportPreset } })}
          >
            {SHAPES.map((shape) => (
              <option key={shape} value={shape}>{shapeNames[shape]}</option>
            ))}
          </select>
        </label>
        <button
          type="button"
          data-starts-work=""
          className="primary-button"
          disabled={story.busy || running || empty || hold !== null}
          title={hold ?? undefined}
          onClick={() => void render.start(project.revision, false)}
        >
          {t("editor.finish.export", { defaultValue: "Export MP4" })}
        </button>
        {job?.state === "running" ? (
          <button type="button" className="secondary-button" onClick={() => void render.cancel()}>
            {t("mixer.preview.cancel", { defaultValue: "Cancel" })}
          </button>
        ) : null}
        <span className="editor-finish__spacer" />
        {variantName === null ? (
          <button
            type="button"
            className="secondary-button"
            disabled={story.busy}
            onClick={() => setVariantName(nextVariantName(project.name, []))}
          >
            {t("editor.variant.save", { defaultValue: "Save as variant" })}
          </button>
        ) : (
          <form
            className="editor-finish__variant"
            onSubmit={(event) => {
              event.preventDefault();
              void saveVariant();
            }}
          >
            <input
              type="text"
              className="text-input"
              value={variantName}
              maxLength={200}
              autoFocus
              aria-label={t("editor.variant.name", { defaultValue: "Name of the variant" })}
              onChange={(event) => setVariantName(event.target.value)}
              onKeyDown={(event) => event.key === "Escape" && setVariantName(null)}
            />
            <button type="submit" className="primary-button" disabled={saving || !variantName.trim()}>
              {saving ? t("editor.variant.saving", { defaultValue: "Saving…" }) : t("storyProjects.dialog.save", { defaultValue: "Save" })}
            </button>
            <button type="button" className="secondary-button" onClick={() => setVariantName(null)}>
              {t("storyboard.cancel", { defaultValue: "Cancel" })}
            </button>
          </form>
        )}
      </div>
      {variantName !== null ? (
        <p className="muted-text">
          {t("editor.variant.hint", { defaultValue: "A copy of this film to try another cut. It uses the same files, so it takes no extra space." })}
        </p>
      ) : null}
      {job?.state === "running" ? (
        <RenderProgress job={job} startedAt={render.startedAt} filmSeconds={timeline.total} title={t("editor.finish.exporting", { defaultValue: "Exporting your film…" })} />
      ) : null}
      {job?.state === "failed" ? (
        <div className="callout error" role="alert">
          <p>{t("editor.finish.failed", { defaultValue: "The export did not finish." })}</p>
          {job.error ? <p className="muted-text">{job.error}</p> : null}
        </div>
      ) : null}
      {done && !running ? (
        <div className="callout editor-finish__done" role="status">
          <p>{t("editor.finish.done", { defaultValue: "Exported {name}", name: fileNameOf(done.file as string) })}</p>
          <button
            type="button"
            className="secondary-button"
            onClick={() => void revealProjectFile(project.id, done.file as string, dataDirectory).then((err) => err && setProblem(err))}
          >
            {t("editor.finish.show", { defaultValue: "Show the file" })}
          </button>
        </div>
      ) : null}
      {render.error && !render.needsVideoTools ? <p className="error-text" role="alert">{render.error}</p> : null}
      {problem ? <p className="error-text" role="alert">{problem}</p> : null}
    </section>
  );
}
