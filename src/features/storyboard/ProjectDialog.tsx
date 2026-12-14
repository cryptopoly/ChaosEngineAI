/**
 * New project (name, start-from template, aspect ratio, resolution, frame rate with fit hints, models) and
 * Rename (name only), on the shared modal classes. Every size and rate stays selectable; the hint is advice.
 */
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Disclosure } from "../../components/Disclosure";
import { useDialogFocus } from "../../hooks/useDialogFocus";
import type { StoryboardExportPreset, StoryboardResolution } from "../../types";
import { FormatFields } from "./FormatFields";
import { DEFAULT_FPS, DEFAULT_RESOLUTION, RESOLUTION_ALIAS, fitContext, type VideoFitSource } from "./formatLogic";
import { FilmModelAdvice } from "./FilmModelAdvice";
import type { ModelChoice } from "./ProjectDefaultsPanel";
import { PROJECT_TEMPLATES, templateById, type ProjectTemplate } from "./projectTemplates";

export interface ProjectDialogResult {
  name: string;
  aspect: StoryboardExportPreset;
  resolution: StoryboardResolution;
  fps: number;
  template: ProjectTemplate["id"];
  imageModel: string | null;
  videoModel: string | null;
}

export interface ProjectDialogProps {
  mode: "create" | "rename";
  initialName?: string;
  busy?: boolean;
  error?: string | null;
  /** Installed video models and the machine, for the fit hint per resolution. */
  fitSource?: VideoFitSource;
  imageModels?: ModelChoice[];
  videoModels?: ModelChoice[];
  onSubmit: (result: ProjectDialogResult) => void;
  onCancel: () => void;
  /** The template picked when the dialog opens (default Blank). */
  initialTemplate?: ProjectTemplate["id"];
}

export function ProjectDialog({
  mode, initialName = "", busy, error, fitSource, imageModels = [], videoModels = [], onSubmit, onCancel, initialTemplate = "blank",
}: ProjectDialogProps) {
  const { t } = useTranslation("studio");
  const [name, setName] = useState(initialName);
  const start = templateById(initialTemplate);
  const [template, setTemplate] = useState<ProjectTemplate["id"]>(start.id);
  const [aspect, setAspect] = useState<StoryboardExportPreset>(start.id === "blank" ? "16:9" : start.aspect);
  const [resolution, setResolution] = useState<StoryboardResolution>(start.id === "blank" ? DEFAULT_RESOLUTION : start.resolution);
  const [fps, setFps] = useState<number>(start.id === "blank" ? DEFAULT_FPS : start.fps);
  const [imageModel, setImageModel] = useState<string | null>(null);
  const [videoModel, setVideoModel] = useState<string | null>(null);
  const trimmed = name.trim();

  const dialog = useRef<HTMLFormElement>(null);
  useDialogFocus(dialog, { onEscape: onCancel });

  const title =
    mode === "create"
      ? t("storyProjects.new", { defaultValue: "New project" })
      : t("storyProjects.menu.rename", { defaultValue: "Rename" });

  function chooseTemplate(id: ProjectTemplate["id"]) {
    const picked = templateById(id);
    setTemplate(id);
    setAspect(picked.aspect);
    setResolution(picked.resolution);
    setFps(picked.fps);
  }

  const templateLabel = (item: ProjectTemplate) => t(`templates.${item.id}`, { defaultValue: item.label });
  const templateMeta = (item: ProjectTemplate) =>
    item.editor
      ? t("templates.editorMeta", { defaultValue: "Your videos, pictures and music" })
      : item.musicVideo
      ? t("templates.musicVideoMeta", { defaultValue: "Starts with the song" })
      : item.shots.length === 0
      ? t("templates.empty", { defaultValue: "No shots" })
      : t("templates.metaFormat", {
          defaultValue: "{aspect} · {resolution} · {fps} fps · {shots, plural, one {# shot} other {# shots}}",
          aspect: item.aspect,
          resolution: RESOLUTION_ALIAS[item.resolution] ?? item.resolution,
          fps: item.fps,
          shots: item.shots.length,
        });
  const automatic = t("board.defaults.automaticName", { defaultValue: "Automatic" });
  const nameOf = (choices: ModelChoice[], id: string | null) => (id ? (choices.find((c) => c.id === id)?.name ?? id) : automatic);

  return (
    <div className="modal-overlay" onMouseDown={(event) => event.target === event.currentTarget && onCancel()}>
      <form
        ref={dialog}
        className="modal-content project-dialog"
        role="dialog"
        aria-modal="true"
        aria-label={title}
        onSubmit={(event) => {
          event.preventDefault();
          if (trimmed) onSubmit({ name: trimmed, aspect, resolution, fps, template, imageModel, videoModel });
        }}
      >
        <div className="modal-header">
          <h3>{title}</h3>
        </div>
        <div className="modal-body">
          <label className="control-stack">
            <span className="eyebrow">{t("storyProjects.dialog.name", { defaultValue: "Name" })}</span>
            <input
              type="text"
              className="text-input"
              value={name}
              maxLength={200}
              data-autofocus=""
              onChange={(event) => setName(event.target.value)}
            />
          </label>
          {mode === "create" ? (
            <>
              <div className="control-stack">
                <span className="eyebrow">{t("templates.startFrom", { defaultValue: "Start from" })}</span>
                <div className="preset-row" role="radiogroup" aria-label={t("templates.startFrom", { defaultValue: "Start from" })}>
                  {PROJECT_TEMPLATES.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      role="radio"
                      aria-checked={template === item.id}
                      className={`preset-pill${template === item.id ? " active" : ""}`}
                      onClick={() => chooseTemplate(item.id)}
                    >
                      <span className="preset-pill-label">{templateLabel(item)}</span>
                      <span className="preset-pill-sub">{templateMeta(item)}</span>
                    </button>
                  ))}
                </div>
                {templateById(template).sample ? (
                  <p className="muted-text" role="status">
                    {t("board.sample.templateNote", {
                      defaultValue: "Copies a finished four-shot film (16:9, 480p, 24 fps) with its stills and clips. Change anything once it is open.",
                    })}
                  </p>
                ) : templateById(template).editor ? (
                  <p className="muted-text" role="status">
                    {t("templates.editorNote", {
                      defaultValue: "Opens on the Editor: add your own videos, pictures and music, trim them and export an MP4. Nothing is generated. Format {aspect}, {resolution}, {fps} fps; change it below.",
                      aspect,
                      resolution: RESOLUTION_ALIAS[resolution] ?? resolution,
                      fps,
                    })}
                  </p>
                ) : templateById(template).musicVideo ? (
                  <p className="muted-text" role="status">
                    {t("templates.musicVideoNote", {
                      defaultValue: "Opens on the Song stage: add the song, then cut it into shots. Format {aspect}, {resolution}, {fps} fps; change it below.",
                      aspect,
                      resolution: RESOLUTION_ALIAS[resolution] ?? resolution,
                      fps,
                    })}
                  </p>
                ) : template !== "blank" ? (
                  <p className="muted-text" role="status">
                    {t("templates.sets", {
                      defaultValue: "{name} set the format to {aspect}, {resolution}, {fps} fps. Change any of them below.",
                      name: templateLabel(templateById(template)),
                      aspect,
                      resolution: RESOLUTION_ALIAS[resolution] ?? resolution,
                      fps,
                    })}
                  </p>
                ) : null}
              </div>
              {templateById(template).sample ? null : (
                <>
                  <FormatFields
                    aspect={aspect}
                    resolution={resolution}
                    fps={fps}
                    fit={fitContext(fitSource, videoModel)}
                    onAspect={setAspect}
                    onResolution={setResolution}
                    onFps={setFps}
                  />
                  {templateById(template).editor ? null : (
                    <Disclosure
                      id="new-project-models"
                      title={t("storyProjects.dialog.models", { defaultValue: "Models" })}
                      summary={`${nameOf(imageModels, imageModel)} · ${nameOf(videoModels, videoModel)}`}
                    >
                      <label className="control-stack">
                        <span className="eyebrow">{t("storyProjects.dialog.imageModel", { defaultValue: "Image model" })}</span>
                        <select className="text-input" value={imageModel ?? ""} onChange={(event) => setImageModel(event.target.value || null)}>
                          <option value="">{t("board.defaults.automatic", { defaultValue: "Automatic (an installed model)" })}</option>
                          {imageModels.map((choice) => <option key={choice.id} value={choice.id}>{choice.name}</option>)}
                        </select>
                      </label>
                      <FilmModelAdvice kind="image" value={imageModel} onPick={setImageModel} />
                      <label className="control-stack">
                        <span className="eyebrow">{t("storyProjects.dialog.videoModel", { defaultValue: "Video model" })}</span>
                        <select className="text-input" value={videoModel ?? ""} onChange={(event) => setVideoModel(event.target.value || null)}>
                          <option value="">{t("board.defaults.automatic", { defaultValue: "Automatic (an installed model)" })}</option>
                          {videoModels.map((choice) => <option key={choice.id} value={choice.id}>{choice.name}</option>)}
                        </select>
                      </label>
                      <FilmModelAdvice kind="video" value={videoModel} onPick={setVideoModel} />
                    </Disclosure>
                  )}
                </>
              )}
            </>
          ) : null}
          {error ? <p className="error-text" role="alert">{error}</p> : null}
        </div>
        <div className="modal-footer">
          <button type="button" className="secondary-button" onClick={onCancel}>
            {t("storyboard.cancel", { defaultValue: "Cancel" })}
          </button>
          <button type="submit" className="primary-button" disabled={!trimmed || busy}>
            {mode === "create"
              ? t("storyProjects.dialog.create", { defaultValue: "Create" })
              : t("storyProjects.dialog.save", { defaultValue: "Save" })}
          </button>
        </div>
      </form>
    </div>
  );
}
