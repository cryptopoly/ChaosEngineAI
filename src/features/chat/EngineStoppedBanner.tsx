import { useTranslation } from "react-i18next";

/** SC-5: the model's engine ended by itself, so nothing answers until the model is loaded again. What the engine
 * printed is in the logs, not here. Stays until the model is loaded, a message is sent or it is dismissed. */
export function EngineStoppedBanner({
  modelName,
  busy,
  onLoadAgain,
  onDismiss,
}: {
  modelName: string;
  busy: boolean;
  onLoadAgain: () => void;
  onDismiss: () => void;
}) {
  const { t } = useTranslation("chat");
  const { t: tCommon } = useTranslation("common");
  return (
    <div className="notice-banner error-banner" role="alert">
      <span>
        {t("engineStopped.message", {
          name: modelName,
          defaultValue: "{name} stopped working and is no longer loaded.",
        })}
      </span>
      <button className="primary-button" type="button" disabled={busy} onClick={onLoadAgain}>
        {t("engineStopped.loadAgain", { defaultValue: "Load again" })}
      </button>
      <button className="secondary-button" type="button" onClick={onDismiss}>
        {tCommon("actions.dismiss", { defaultValue: "Dismiss" })}
      </button>
    </div>
  );
}
