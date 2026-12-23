/** A shot in the film whose file is gone (ST-7): what is missing, and the ways forward: make it again, or find the file
 *  (the shot editor's Import points the take at it). */
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";

export function LostNote({ text, children, onFind }: { text: string; children?: ReactNode; onFind: () => void }) {
  const { t } = useTranslation("studio");
  return (
    <div className="callout warning flow-make__notice" role="note">
      <span>{text}</span>
      {children}
      <button type="button" className="secondary-button" onClick={onFind}>{t("flow.missing.find", { defaultValue: "Find the file" })}</button>
    </div>
  );
}
