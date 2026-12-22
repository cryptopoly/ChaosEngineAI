/**
 * The shot editor's Import footage group (moved out of `ShotEditorDrawer`): a file path, then this project's own
 * takes and the gallery files made for it, then the rest of the galleries under "Other projects and the
 * galleries" (`importFootage.ts` decides what goes where). A missing take is relinked to the path instead.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { OutputImage } from "../../components/OutputImage";
import type { ImageOutputArtifact, StoryboardProject, StoryboardShot, VideoOutputArtifact } from "../../types";
import { projectTakeChoices, splitGallery } from "./importFootage";
import { PathField } from "./PathField";
import { ProjectImage } from "./ProjectMedia";
import { importKindOf } from "./storyboardLogic";
import type { RunOp } from "./useStoryboard";

/** Tiles shown at first in each list; "Show more" adds as many again. */
const LIMIT = 8;

export interface ShotImportFootageProps {
  project: StoryboardProject;
  shot: StoryboardShot;
  imageGallery: ImageOutputArtifact[];
  videoGallery: VideoOutputArtifact[];
  busy: boolean;
  op: RunOp;
  /** After an import the button that ran it may be gone: the drawer keeps the focus. */
  onImported: () => void;
}

function StillTiles({ items, busy, onPick }: { items: ImageOutputArtifact[]; busy: boolean; onPick: (path: string) => void }) {
  return (
    <div className="input-image-gallery">
      {items.map((item) => (
        <button
          key={item.artifactId}
          type="button"
          className="input-image-choice"
          title={item.projectName ? `${item.projectName}: ${item.prompt}` : item.prompt}
          disabled={busy}
          onClick={() => onPick(item.imagePath as string)}
        >
          <OutputImage src={item.previewUrl} alt={item.prompt} className="input-image-thumb" />
        </button>
      ))}
    </div>
  );
}

function ClipRows({ items, busy, label, onPick }: { items: VideoOutputArtifact[]; busy: boolean; label: string; onPick: (path: string) => void }) {
  return (
    <ul className="shot-editor__clips">
      {items.map((item) => (
        <li key={item.artifactId}>
          <span className="shot-editor__clip-name" title={item.prompt}>
            {item.projectName ? `${item.projectName} · ` : ""}{item.prompt || item.modelName}
          </span>
          <button type="button" className="secondary-button" disabled={busy} onClick={() => onPick(item.videoPath as string)}>
            {label}
          </button>
        </li>
      ))}
    </ul>
  );
}

export function ShotImportFootage({ project, shot, imageGallery, videoGallery, busy, op, onImported }: ShotImportFootageProps) {
  const { t } = useTranslation("studio");
  const [error, setError] = useState<string | null>(null);
  const [takeLimit, setTakeLimit] = useState(LIMIT);
  const takes = projectTakeChoices(project, shot.id);
  const stills = splitGallery(imageGallery, project, (item) => item.imagePath);
  const clips = splitGallery(videoGallery, project, (item) => item.videoPath);
  const useClip = t("board.editor.useClip", { defaultValue: "Use as clip" });
  const hasOther = stills.other.length > 0 || clips.other.length > 0;

  async function importFootage(args: { still?: string; clip?: string }) {
    setError(null);
    const ok = await op("import_take", { shotId: shot.id, ...args });
    if (!ok) setError(t("board.editor.importFailed", { defaultValue: "That file could not be imported." }));
    onImported();
  }

  async function importPath(path: string) {
    const kind = importKindOf(path);
    if (!kind) {
      setError(t("board.editor.importKind", { defaultValue: "Pick an image (png, jpg, webp) or a video (mp4, mov, webm)." }));
      return;
    }
    if (shot.status === "missing") {
      setError(null);
      await op("relink", { id: shot.id, path });
      return;
    }
    await importFootage(kind === "still" ? { still: path } : { clip: path });
  }

  return (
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

      <div className="shot-editor__gallery" data-testid="import-this-project">
        <span className="eyebrow">{t("board.editor.fromProject", { defaultValue: "From this project" })}</span>
        {takes.length === 0 && stills.project.length === 0 && clips.project.length === 0 ? (
          <p className="muted-text">{t("board.editor.fromProjectNone", { defaultValue: "No other shot of this project has a still or a clip yet." })}</p>
        ) : null}
        {takes.length > 0 ? (
          <div className="input-image-gallery">
            {takes.slice(0, takeLimit).map((take) => {
              const name = take.still && take.clip
                ? t("board.editor.takeBoth", { defaultValue: "Shot {shot}, take {take}: still and clip", shot: take.shotNumber, take: take.takeNumber })
                : take.still
                  ? t("board.editor.takeStill", { defaultValue: "Shot {shot}, take {take}: still", shot: take.shotNumber, take: take.takeNumber })
                  : t("board.editor.takeClip", { defaultValue: "Shot {shot}, take {take}: clip", shot: take.shotNumber, take: take.takeNumber });
              return (
                <button
                  key={take.key}
                  type="button"
                  className="input-image-choice shot-editor__take"
                  title={name}
                  aria-label={name}
                  disabled={busy}
                  onClick={() => void importFootage({ ...(take.still ? { still: take.still } : {}), ...(take.clip ? { clip: take.clip } : {}) })}
                >
                  {take.still ? (
                    <ProjectImage projectId={project.id} rel={take.still} version={take.still} className="input-image-thumb" thumb={256} />
                  ) : (
                    <span className="shot-editor__take-text">{take.shotNumber}.{take.takeNumber}</span>
                  )}
                </button>
              );
            })}
          </div>
        ) : null}
        {takes.length > takeLimit ? (
          <button type="button" className="secondary-button" onClick={() => setTakeLimit((n) => n + LIMIT)}>
            {t("picker.showMore", { defaultValue: "Show more" })}
          </button>
        ) : null}
        {stills.project.length > 0 ? <StillTiles items={stills.project} busy={busy} onPick={(still) => void importFootage({ still })} /> : null}
        {clips.project.length > 0 ? <ClipRows items={clips.project} busy={busy} label={useClip} onPick={(clip) => void importFootage({ clip })} /> : null}
      </div>

      {hasOther ? (
        <details className="shot-editor__other" data-testid="import-other-projects">
          <summary>{t("board.editor.otherProjects", { defaultValue: "Other projects and the galleries" })}</summary>
          {stills.other.length > 0 ? (
            <div className="shot-editor__gallery">
              <span className="eyebrow">{t("board.editor.fromImageGallery", { defaultValue: "From the Image Gallery" })}</span>
              <StillTiles items={stills.other.slice(0, LIMIT)} busy={busy} onPick={(still) => void importFootage({ still })} />
            </div>
          ) : null}
          {clips.other.length > 0 ? (
            <div className="shot-editor__gallery">
              <span className="eyebrow">{t("board.editor.fromVideoGallery", { defaultValue: "From the Video Gallery" })}</span>
              <ClipRows items={clips.other.slice(0, LIMIT)} busy={busy} label={useClip} onPick={(clip) => void importFootage({ clip })} />
            </div>
          ) : null}
        </details>
      ) : null}
      {error ? <p className="error-text">{error}</p> : null}
    </section>
  );
}
