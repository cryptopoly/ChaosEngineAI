/**
 * Under a text field whose text also changed elsewhere (another window, the lead) while someone typed in it: their
 * words are in the field and saved, the other text waits here until they take it or keep theirs (`typedWords.ts`).
 */
import { useTranslation } from "react-i18next";
import "../unsaved.css";

export function OtherTextNotice({ texts, show = (text) => text, onUse, onKeepMine }: {
  texts: readonly string[];
  /** A text as it reads. */
  show?: (text: string) => string;
  onUse: (text: string) => void;
  onKeepMine: () => void;
}) {
  const { t } = useTranslation("studio");
  return (
    <div className="unsaved-text" role="status">
      <p className="unsaved-text__head">
        <strong>{t("board.unsaved.other.title", { defaultValue: "This text also changed elsewhere" })}</strong>{" "}
        <span className="muted-text">
          {t("board.unsaved.other.note", { defaultValue: "Your words stay in the field and are saved. The other text:" })}
        </span>
      </p>
      {texts.map((text) => (
        <div key={text} className="unsaved-text__other">
          <blockquote className="unsaved-text__text">{show(text) || t("board.unsaved.empty", { defaultValue: "(empty)" })}</blockquote>
          <button type="button" className="secondary-button" onClick={() => onUse(text)}>
            {t("board.unsaved.other.use", { defaultValue: "Use this text" })}
          </button>
        </div>
      ))}
      <div className="unsaved-text__actions">
        <button type="button" className="unsaved-text__dismiss" onClick={onKeepMine}>
          {t("board.unsaved.other.keepMine", { defaultValue: "Keep mine" })}
        </button>
      </div>
    </div>
  );
}
