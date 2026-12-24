import { useTranslation } from "react-i18next";
import type { ClipFailure } from "./clipFailure";

/** Why a clip was not made, in the run dialog and in its place on the page while that is hidden. */
export function ClipFailureNote({ failure }: { failure: ClipFailure }) {
  const { t } = useTranslation("studio");
  return (
    <div className="callout error clip-failure" role="alert">
      <p>{failure.text}</p>
      {failure.canRunAnyway ? (
        <p className="muted-text">
          {t("clipsPage.runAnywayHint", { defaultValue: "The memory figure is an estimate. You can run it anyway: it may be slow, or stop half way." })}
        </p>
      ) : null}
      {failure.hint ? (
        <p className="muted-text">
          {t("video.modal.errorHint", {
            defaultValue: "Adjust the prompt, resolution, or frame count, then try again. The gallery keeps any earlier successful clips.",
          })}
        </p>
      ) : null}
      {failure.raw ? (
        <details className="debug-details">
          <summary>{t("error.technicalDetails", { defaultValue: "Technical details" })}</summary>
          <pre>{failure.raw}</pre>
        </details>
      ) : null}
    </div>
  );
}
