/** A gallery whose list is not here: still being read, or not readable. Neither may look like "nothing saved yet" (M8),
 * nor may what was made meanwhile look like all there is: then it stays as a line above those. */
import { useTranslation } from "react-i18next";
import type { OutputsLoad } from "../../utils/outputsLoad";

export interface GalleryListWaitProps {
  load: Exclude<OutputsLoad, "ready">;
  loading: string;
  failed: string;
  /** Some items are shown under it. */
  above?: boolean;
  onRetry?: () => void;
}

export function GalleryListWait({ load, loading, failed, above = false, onRetry }: GalleryListWaitProps) {
  const { t } = useTranslation("common");
  const retry = onRetry ? (
    <button className="secondary-button" type="button" onClick={onRetry}>
      {t("actions.tryAgain", { defaultValue: "Try again" })}
    </button>
  ) : null;
  if (above) {
    return load === "loading" ? (
      <p className="muted-text" role="status">{loading}</p>
    ) : (
      <div className="notice-banner warn-banner" role="alert">
        <span>{failed}</span>
        {retry}
      </div>
    );
  }
  return (
    <div className="empty-state image-empty-state">
      {load === "loading" ? (
        <p role="status">{loading}</p>
      ) : (
        <div className="image-empty-state-copy">
          <p role="alert">{failed}</p>
          {retry ? <div className="button-row">{retry}</div> : null}
        </div>
      )}
    </div>
  );
}
