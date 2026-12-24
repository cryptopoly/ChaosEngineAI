import { useTranslation } from "react-i18next";

/** The model list of an area could not be read (IMG-16): said as such, with the way to ask again. */
export function ModelsUnread({ kind, onRetry }: { kind: "image" | "video"; onRetry?: () => void }) {
  const { t } = useTranslation("studio");
  return (
    <div className="callout warning" role="status" data-testid="models-unread">
      <p>
        {kind === "image"
          ? t("picturePages.unread.image", { defaultValue: "The list of image models could not be read." })
          : t("picturePages.unread.video", { defaultValue: "The list of video models could not be read." })}
      </p>
      {onRetry ? (
        <div className="button-row">
          <button type="button" className="secondary-button" onClick={onRetry}>
            {t("picturePages.unread.retry", { defaultValue: "Try again" })}
          </button>
        </div>
      ) : null}
    </div>
  );
}
