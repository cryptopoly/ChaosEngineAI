/**
 * New project (name, start-from template, aspect ratio, resolution, frame rate with fit hints, and every model kind:
 * pictures, clips, music, effects and the writer) and Rename (name only), on the shared modal classes. Every size and
 * rate stays selectable; the hint is advice.
 */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Disclosure } from "../../components/Disclosure";
import { fetchFilmSizes, type FilmSizes } from "../../api/storyboardLead";
import { useDialogFocus } from "../../hooks/useDialogFocus";
import type { StoryboardExportPreset, StoryboardResolution } from "../../types";
import { FormatFields } from "./FormatFields";
import { DEFAULT_FPS, DEFAULT_RESOLUTION, RESOLUTION_ALIAS, fitContext, type VideoFitSource } from "./formatLogic";
import { FilmModelAdvice } from "./FilmModelAdvice";
import { audioChoices, useAudioModels } from "./flow/overview/audioModels";
import type { ChatModelChoice } from "./PlanModelBar";
import type { ModelChoice } from "./ProjectDefaultsPanel";
import { OFFERED_TEMPLATES, templateById, type ProjectTemplate } from "./projectTemplates";

export interface ProjectDialogResult {
  name: string;
  aspect: StoryboardExportPreset;
  resolution: StoryboardResolution;
  fps: number;
  template: ProjectTemplate["id"];
  imageModel: string | null;
  videoModel: string | null;
  /** Schema 4: null is Automatic; "none" on music or effects means the film has none. */
  musicModel: string | null;
  soundModel: string | null;
  /** The writer; null is the loaded chat model. */
  chatModel: string | null;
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
  /** Installed chat models, for the writer. */
  chatModels?: ChatModelChoice[];
  onSubmit: (result: ProjectDialogResult) => void;
  onCancel: () => void;
  /** The template picked when the dialog opens (default Blank). */
  initialTemplate?: ProjectTemplate["id"];
}

export function ProjectDialog({
  mode, initialName = "", busy, error, fitSource, imageModels = [], videoModels = [], chatModels = [], onSubmit, onCancel, initialTemplate = "blank",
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
  const [musicModel, setMusicModel] = useState<string | null>(null);
  const [soundModel, setSoundModel] = useState<string | null>(null);
  const [chatModel, setChatModel] = useState<string | null>(null);
  const audio = useAudioModels(mode === "create");
  const trimmed = name.trim();
  const ownFiles = Boolean(templateById(template).editor);
  const [sizes, setSizes] = useState<FilmSizes | null>(null);
  useEffect(() => {
    if (mode !== "create" || ownFiles) return;
    let live = true;
    fetchFilmSizes(aspect, fps, videoModel)
      .then((answer) => live && setSizes(answer))
      .catch(() => live && setSizes(null));
    return () => {
      live = false;
    };
  }, [mode, ownFiles, aspect, fps, videoModel]);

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
      : !item.sample
      ? t("templates.blankMeta", { defaultValue: "Shots planned on Overview" })
      : t("templates.metaFormat", {
          defaultValue: "{aspect} · {resolution} · {fps} fps · {shots, plural, one {# shot} other {# shots}}",
          aspect: item.aspect,
          resolution: RESOLUTION_ALIAS[item.resolution] ?? item.resolution,
          fps: item.fps,
          shots: item.shots.length,
        });
  const automatic = t("board.defaults.automaticName", { defaultValue: "Automatic" });
  const nameOf = (choices: ModelChoice[], id: string | null) => (id ? (choices.find((c) => c.id === id)?.name ?? id) : automatic);
  /** "Automatic (an installed model)", or "Automatic (none installed yet)" when nothing of that kind is installed (m3). */
  const automaticOf = (choices: readonly unknown[]) => choices.length > 0
    ? t("board.defaults.automatic", { defaultValue: "Automatic (an installed model)" })
    : t("flow.overview.models.automaticNone", { defaultValue: "Automatic (none installed yet)" });
  const writerName = chatModel ? (chatModels.find((c) => c.key === chatModel)?.label ?? chatModel) : t("flow.overview.models.writerAny", { defaultValue: "The loaded chat model" });
  const notInstalled = (model: string) => t("flow.overview.models.notInstalled", { defaultValue: "{name} (not installed)", name: model });
  const musicChoices = audioChoices(audio?.music ?? [], musicModel, notInstalled);
  const soundChoices = audioChoices(audio?.sound ?? [], soundModel, notInstalled);
  const noMusic = t("flow.overview.models.noMusic", { defaultValue: "No music" });
  const clipSoundOnly = t("flow.overview.models.clipSoundOnly", { defaultValue: "Clip sound only" });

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
          if (trimmed) onSubmit({ name: trimmed, aspect, resolution, fps, template, imageModel, videoModel, musicModel, soundModel, chatModel });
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
                  {OFFERED_TEMPLATES.map((item) => (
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
) : (
                  <p className="muted-text" role="status">
                    {t("templates.blankNote", {
                      defaultValue: "Opens on Overview, where you write the brief and pick the shot list: Trailer, Dialogue scene, Music video, or free.",
                    })}
                  </p>
                )}
              </div>
              {templateById(template).sample ? null : (
                <>
                  <FormatFields
                    aspect={aspect}
                    resolution={resolution}
                    fps={fps}
                    fit={ownFiles ? { model: null } : fitContext(fitSource, videoModel ?? sizes?.modelId ?? null)}
                    sizes={ownFiles ? undefined : sizes}
                    onAspect={setAspect}
                    onResolution={setResolution}
                    onFps={setFps}
                  />
                  {templateById(template).editor ? null : (
                    <Disclosure
                      id="new-project-models"
                      title={t("storyProjects.dialog.models", { defaultValue: "Models" })}
                      summary={[
                        nameOf(imageModels, imageModel),
                        nameOf(videoModels, videoModel),
                        musicModel === "none" ? noMusic : nameOf(musicChoices, musicModel),
                        soundModel === "none" ? clipSoundOnly : nameOf(soundChoices, soundModel),
                        writerName,
                      ].join(" · ")}
                    >
                      <label className="control-stack">
                        <span className="eyebrow">{t("flow.overview.models.pictures", { defaultValue: "Pictures" })}</span>
                        <select className="text-input" value={imageModel ?? ""} onChange={(event) => setImageModel(event.target.value || null)}>
                          <option value="">{automaticOf(imageModels)}</option>
                          {imageModels.map((choice) => <option key={choice.id} value={choice.id}>{choice.name}</option>)}
                        </select>
                      </label>
                      <FilmModelAdvice kind="image" value={imageModel} other={videoModel} saysCannotRun onPick={setImageModel} />
                      <label className="control-stack">
                        <span className="eyebrow">{t("flow.overview.models.clips", { defaultValue: "Clips" })}</span>
                        <select className="text-input" value={videoModel ?? ""} onChange={(event) => setVideoModel(event.target.value || null)}>
                          <option value="">{automaticOf(videoModels)}</option>
                          {videoModels.map((choice) => <option key={choice.id} value={choice.id}>{choice.name}</option>)}
                        </select>
                      </label>
                      <FilmModelAdvice kind="video" value={videoModel} other={imageModel} saysCannotRun onPick={setVideoModel} />
                      <label className="control-stack">
                        <span className="eyebrow">{t("flow.overview.models.music", { defaultValue: "Music" })}</span>
                        <select className="text-input" value={musicModel ?? ""} onChange={(event) => setMusicModel(event.target.value || null)}>
                          <option value="">{audio === null ? automatic : automaticOf(musicChoices)}</option>
                          {musicChoices.map((choice) => <option key={choice.id} value={choice.id}>{choice.name}</option>)}
                          <option value="none">{noMusic}</option>
                        </select>
                      </label>
                      <label className="control-stack">
                        <span className="eyebrow">{t("flow.overview.models.effects", { defaultValue: "Effects" })}</span>
                        <select className="text-input" value={soundModel ?? ""} onChange={(event) => setSoundModel(event.target.value || null)}>
                          <option value="">{audio === null ? automatic : automaticOf(soundChoices)}</option>
                          {soundChoices.map((choice) => <option key={choice.id} value={choice.id}>{choice.name}</option>)}
                          <option value="none">{clipSoundOnly}</option>
                        </select>
                      </label>
                      <label className="control-stack">
                        <span className="eyebrow">{t("flow.overview.models.writer", { defaultValue: "Writer" })}</span>
                        <select className="text-input" value={chatModel ?? ""} onChange={(event) => setChatModel(event.target.value || null)}>
                          <option value="">{t("flow.overview.models.writerAny", { defaultValue: "The loaded chat model" })}</option>
                          {chatModels.map((choice) => <option key={choice.key} value={choice.key}>{choice.label}</option>)}
                        </select>
                      </label>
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
