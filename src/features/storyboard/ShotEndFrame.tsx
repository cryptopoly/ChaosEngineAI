/** The shot editor's End frame group: the picture the clip should finish on, with its picker (moved out of `ShotEditorDrawer`). */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { ImageOutputArtifact, StoryboardProject, StoryboardShot } from "../../types";
import { ProjectImage } from "./ProjectMedia";
import { ReferenceImagePicker } from "./ReferenceImagePicker";
import type { RunOp } from "./useStoryboard";

export interface ShotEndFrameProps {
  project: StoryboardProject;
  shot: StoryboardShot;
  number: number;
  imageGallery: ImageOutputArtifact[];
  disabled: boolean;
  op: RunOp;
}

export function ShotEndFrame({ project, shot, number, imageGallery, disabled, op }: ShotEndFrameProps) {
  const { t } = useTranslation("studio");
  const [pickingEnd, setPickingEnd] = useState(false);
  return (
    <>
      <fieldset className="shot-editor__refs shot-editor__end">
        <legend className="eyebrow">{t("board.editor.endFrame", { defaultValue: "End frame" })}</legend>
        <p className="muted-text">
          {t("board.editor.endFrameHint", {
            defaultValue: "The picture the clip should finish on. Only LTX-2 models and MiniMax H3 use it; the others will ask you to remove it.",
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
          <button type="button" className="secondary-button" disabled={disabled} onClick={() => setPickingEnd(true)}>
            {shot.endImage
              ? t("board.editor.endFrameChange", { defaultValue: "Change end frame" })
              : t("board.editor.endFramePick", { defaultValue: "Choose end frame" })}
          </button>
          {shot.endImage ? (
            <button
              type="button"
              className="secondary-button"
              disabled={disabled}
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
    </>
  );
}
