import { useTranslation } from "react-i18next";

/**
 * The mark after a beta feature's name: a lower-case italic "beta" in the muted colour, with no badge shape. Screen
 * readers hear "(beta)", so the name reads "Studio Projects (beta)".
 */
export function BetaMark() {
  const { t } = useTranslation("common");
  const word = t("beta", { defaultValue: "beta" });
  return (
    <>
      {" "}
      <em className="nav-beta" aria-hidden="true">{word}</em>
      <span className="sr-only">({word})</span>
    </>
  );
}
