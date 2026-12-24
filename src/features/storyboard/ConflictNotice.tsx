/** A change that did not take effect, since what it is about changed elsewhere first: said at the foot of the window, where
 * it is seen however far down the page is (SF-03). It stays until it is closed. */
import { useTranslation } from "react-i18next";
import { CloseIcon } from "../../components/icons/ActionIcons";

export function ConflictNotice({ onDismiss }: { onDismiss: () => void }) {
  const { t } = useTranslation("studio");
  return (
    <div className="conflict-notice" role="status">
      <span>{t("board.conflictNotice", { defaultValue: "Your last change was not made: this changed elsewhere first. You now see the latest." })}</span>
      <button type="button" className="conflict-notice__dismiss" aria-label={t("storyboard.dismiss", { defaultValue: "Dismiss" })} onClick={onDismiss}>
        <CloseIcon aria-hidden="true" />
      </button>
    </div>
  );
}
