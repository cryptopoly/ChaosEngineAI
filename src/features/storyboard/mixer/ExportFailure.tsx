/**
 * Why an export stopped, in the shared pattern for failures: a plain sentence that names the shot by its place and title
 * when one shot stopped it (VID-04), and the technical text folded away. Used by the Export step and the clip editor.
 */
import { useTranslation } from "react-i18next";
import type { StoryboardProject, StoryboardRenderJob } from "../../../types";

export function ExportFailure({ project, job }: { project: StoryboardProject; job: StoryboardRenderJob }) {
  const { t } = useTranslation("studio");
  const failed = job.failedShot;
  // Where the shot stands and what it is called now; one that was removed since, as it was at the export.
  const at = project.shots.findIndex((shot) => shot.id === failed?.id);
  const n = at < 0 ? failed?.number : at + 1;
  const title = (at < 0 ? failed?.title : project.shots[at].title)?.trim();
  const shot = title
    ? t("board.editor.titleNamed", { defaultValue: "Shot {n}: {title}", n, title })
    : t("board.shot.untitled", { defaultValue: "Shot {n}", n });
  return (
    <>
      <p>
        {!failed
          ? t("mixer.export.failedShort", { defaultValue: "Export failed. Nothing was written." })
          : failed.unreadable
            ? t("exportFailure.unreadable", {
                defaultValue: "The export stopped at \"{shot}\": its file cannot be read. Take the shot out of the film or give it another file, then export again.",
                shot,
              })
            : t("exportFailure.shot", { defaultValue: "The export stopped at \"{shot}\". Nothing was written.", shot })}
      </p>
      {job.error ? (
        <details className="debug-details">
          <summary>{t("error.technicalDetails", { defaultValue: "Technical details" })}</summary>
          <pre>{job.error}</pre>
        </details>
      ) : null}
    </>
  );
}
