/** The launch dialog's line on why TensorFold is not offered for the selected model, and the downloaded models it
 * does serve (B1296). */
import { useTranslation } from "react-i18next";

export function TensorfoldNotOffered({
  modelName,
  served,
  onSelect,
}: {
  modelName: string;
  served: Array<{ key: string; label: string }>;
  onSelect: (key: string) => void;
}) {
  const { t } = useTranslation("common");
  return (
    <p className="muted-text model-launch-tensorfold-note">
      {t("modelLaunchModal.tensorfoldNotOffered", {
        defaultValue: "TensorFold is not offered for {model}: it runs only the conversions it was tested with, matched by their exact repo.",
        model: modelName,
      })}{" "}
      {served.length > 0 ? (
        <>
          {t("modelLaunchModal.tensorfoldServes", { defaultValue: "Of your downloaded models it runs:" })}{" "}
          {served.map((option, index) => (
            <span key={option.key}>
              {index > 0 ? ", " : null}
              <button type="button" className="link-button" onClick={() => onSelect(option.key)}>
                {option.label}
              </button>
            </span>
          ))}
        </>
      ) : (
        t("modelLaunchModal.tensorfoldServesNone", { defaultValue: "None of your downloaded models is one of them." })
      )}
    </p>
  );
}
