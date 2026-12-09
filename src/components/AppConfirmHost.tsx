/** Draws the oldest open ``appConfirm`` ask as an app dialog: Escape and the backdrop cancel, and focus starts on
 * Cancel, the safe button, so a stray Enter never deletes or loads anything. */
import React, { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { answerConfirm, subscribeConfirm, type ConfirmRequest } from "../utils/appConfirm";
import { backdropDismiss } from "../utils/backdropDismiss";

export function AppConfirmHost() {
  const { t } = useTranslation("common");
  const [queue, setQueue] = useState<readonly ConfirmRequest[]>([]);
  const cancelRef = useRef<HTMLButtonElement>(null);
  useEffect(() => subscribeConfirm(setQueue), []);
  const request = queue[0];

  useEffect(() => {
    if (!request) return;
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    cancelRef.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        answerConfirm(request.id, false);
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      previous?.focus?.();
    };
  }, [request]);

  if (!request) return null;
  return <ConfirmDialog request={request} cancelRef={cancelRef} />;
}

/** One ask, drawn: the title, the message (line breaks kept), Cancel and the confirm button. */
export function ConfirmDialog({
  request,
  cancelRef,
}: {
  request: ConfirmRequest;
  cancelRef?: React.Ref<HTMLButtonElement>;
}) {
  const { t } = useTranslation("common");
  const titleId = `app-confirm-title-${request.id}`;
  const bodyId = `app-confirm-body-${request.id}`;
  const cancel = () => answerConfirm(request.id, false);
  return (
    <div className="modal-overlay app-confirm-overlay" {...backdropDismiss(cancel)}>
      <div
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
          <button ref={cancelRef} className="secondary-button" type="button" onClick={cancel}>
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
