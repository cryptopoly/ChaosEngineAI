/**
 * Listens for the HTML Challenge previews' own reports of a script error or a blank page and marks the slot (moved
 * out of HtmlChallengeTab, B1408). A report on a saved challenge is written to its manifest through ``persist``.
 */
import { type Dispatch, type SetStateAction, useEffect } from "react";
import type { CompareTarget } from "../CompareView";
import {
  type ChallengeSlotState,
  type HtmlValidation,
  htmlValidationForState,
  htmlValidationLabels,
  isCompareTarget,
  isHtmlValidationStatus,
  validationMessage,
} from "../htmlChallengeHelpers";

export function usePreviewValidation(
  manifestId: string | undefined,
  setSlotStates: Dispatch<SetStateAction<Record<CompareTarget, ChallengeSlotState>>>,
  persist: (challengeId: string, target: CompareTarget, validation: HtmlValidation) => Promise<void>,
) {
  useEffect(() => {
    function handlePreviewValidation(event: MessageEvent) {
      const data = event.data as {
        __htmlChallengePreviewValidation?: boolean;
        slotId?: unknown;
        status?: unknown;
        message?: unknown;
      } | null;
      if (!data?.__htmlChallengePreviewValidation) return;
      if (!isCompareTarget(data.slotId) || !isHtmlValidationStatus(data.status)) return;
      const target = data.slotId;
      const status = data.status;
      if (status === "valid") return;
      if (status !== "script-error" && status !== "blank-render") return;
      const message = typeof data.message === "string" ? data.message.trim() : "";
      const validation: HtmlValidation = {
        status,
        label: htmlValidationLabels[status],
        issues: message ? [message] : [],
        source: "runtime",
        updatedAt: new Date().toISOString(),
      };
      let shouldPersist = false;
      setSlotStates((current) => {
        const previous = current[target];
        const currentValidation = htmlValidationForState(previous);
        if (currentValidation?.status === "no-html") return current;
        if (status === "blank-render" && currentValidation?.status && currentValidation.status !== "valid") {
          return current;
        }
        if (
          currentValidation?.status === validation.status
          && validationMessage(currentValidation) === validationMessage(validation)
        ) {
          return current;
        }
        shouldPersist = Boolean(manifestId);
        return {
          ...current,
          [target]: {
            ...previous,
            validHtmlDocument: false,
            htmlValidation: validation,
          },
        };
      });
      if (shouldPersist && manifestId) {
        void persist(manifestId, target, validation);
      }
    }

    window.addEventListener("message", handlePreviewValidation);
    return () => window.removeEventListener("message", handlePreviewValidation);
  }, [manifestId]);
}
