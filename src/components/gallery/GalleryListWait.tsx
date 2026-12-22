/** A gallery whose list is not here: still being read, or not readable. Neither may look like "nothing saved yet" (M8). */
import { useTranslation } from "react-i18next";
import type { OutputsLoad } from "../../utils/outputsLoad";

export interface GalleryListWaitProps {
  load: Exclude<OutputsLoad, "ready">;
  loading: string;
  failed: string;
  onRetry?: () => void;
}

export function GalleryListWait({ load, loading, failed, onRetry }: GalleryListWaitProps) {
  const { t } = useTranslation("common");
  return (
    <div className="empty-state image-empty-state">
      {load === "loading" ? (
        <p role="status">{loading}</p>
      ) : (
        <div className="image-empty-state-copy">
          <p role="alert">{failed}</p>
          {onRetry ? (
            <div className="button-row">
              <button className="secondary-button" type="button" onClick={onRetry}>
                {t("actions.tryAgain", { defaultValue: "Try again" })}
              </button>
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
}
