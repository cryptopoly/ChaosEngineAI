/** Draws the oldest open ``appConfirm`` ask as an app dialog: Escape and the backdrop cancel, focus starts on
 * Cancel, the safe button, so a stray Enter never deletes or loads anything, Tab stays inside the dialog and focus
 * goes back where it was when it closes (``useDialogFocus``, SHELL-25). */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useDialogFocus } from "../hooks/useDialogFocus";
import { answerConfirm, subscribeConfirm, type ConfirmRequest } from "../utils/appConfirm";
import { backdropDismiss } from "../utils/backdropDismiss";

export function AppConfirmHost() {
  const [queue, setQueue] = useState<readonly ConfirmRequest[]>([]);
  useEffect(() => subscribeConfirm(setQueue), []);
  const request = queue[0];

  // Escape is caught first and stopped here, so a dialog under this one does not close with it.
  useEffect(() => {
    if (!request) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        answerConfirm(request.id, false);
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [request]);

  if (!request) return null;
  return <ConfirmDialog key={request.id} request={request} />;
}

/** One ask, drawn: the title, the message (line breaks kept), Cancel and the confirm button. */
export function ConfirmDialog({ request }: { request: ConfirmRequest }) {
  const { t } = useTranslation("common");
  const dialogRef = useRef<HTMLDivElement>(null);
  useDialogFocus(dialogRef);
  const titleId = `app-confirm-title-${request.id}`;
  const bodyId = `app-confirm-body-${request.id}`;
  const cancel = () => answerConfirm(request.id, false);
  return (
    <div className="modal-overlay app-confirm-overlay" {...backdropDismiss(cancel)}>
      <div
        ref={dialogRef}
        className="modal-content app-confirm"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={bodyId}
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <h3 id={titleId}>{request.title ?? t("appConfirm.title", { defaultValue: "Please confirm" })}</h3>
        </div>
        <div className="modal-body">
          <p id={bodyId} className="app-confirm__message">{request.message}</p>
        </div>
        <div className="modal-footer">
          <button className="secondary-button" type="button" data-autofocus onClick={cancel}>
            {request.cancelLabel ?? t("appConfirm.cancel", { defaultValue: "Cancel" })}
          </button>
          <button
            className={request.tone === "danger" ? "secondary-button danger-button" : "primary-button"}
            type="button"
            onClick={() => answerConfirm(request.id, true)}
          >
            {request.confirmLabel ?? t("appConfirm.confirm", { defaultValue: "OK" })}
          </button>
        </div>
      </div>
    </div>
  );
}
