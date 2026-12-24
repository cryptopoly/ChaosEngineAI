import { useTranslation } from "react-i18next";

/** What the backend takes as a prompt (`ImageGenerationRequest`, `VideoGenerationRequest`). */
const LIMIT = 4000;
const SHOWN_FROM = 3500;

/** The length of a prompt near the limit, and that it is too long before Generate says so (IMG-21). */
export function PromptLength({ text }: { text: string }) {
  const { t } = useTranslation("studio");
  // Counted as the backend counts: an emoji is one.
  const length = text.length < SHOWN_FROM ? 0 : [...text].length;
  if (length < SHOWN_FROM) return null;
  return (
    <p className="muted-text" data-testid="prompt-length">
      {t("picturePages.promptLength.count", { defaultValue: "{length, number} of {limit, number} characters.", length, limit: LIMIT })}
      {length > LIMIT ? (
        <>{" "}<strong role="alert">{t("picturePages.promptLength.over", { defaultValue: "The prompt is too long: shorten it to generate." })}</strong></>
      ) : null}
    </p>
  );
}
