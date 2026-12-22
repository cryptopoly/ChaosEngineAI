/**
 * The lead holds the project while it works or has a render running (D0230): a second render, an export or a chat
 * model load in the same project would fight it for memory. The shell provides the reason as a sentence; a button
 * that starts such work reads it with `useLeadHold`, turns itself off and uses it as its title. Editing text, order
 * and cast does not read it and stays possible.
 */
import { createContext, useContext } from "react";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import { jobWhatText } from "./jobWhat";
import type { LeadHold } from "./leadGate";

const LeadHoldContext = createContext<string | null>(null);
export const LeadHoldProvider = LeadHoldContext.Provider;

/** Why heavy work is off right now ("Do the rest is making clip 2 of 4."), or null when nothing holds the project. */
export function useLeadHold(): string | null {
  return useContext(LeadHoldContext);
}

/** Whether the stopped run's card carries on the batch it was making (`runKeepsBatch`, ST-24). */
const RunKeepsBatchContext = createContext(false);
export const RunKeepsBatchProvider = RunKeepsBatchContext.Provider;
export function useRunKeepsBatch(): boolean {
  return useContext(RunKeepsBatchContext);
}

export function holdReason(t: TFunction<"studio">, hold: LeadHold | null): string | null {
  if (!hold) return null;
  const what = jobWhatText(t as never, hold.what);
  if (what) return t("lead.hold.making", { defaultValue: "Do the rest is making {what}.", what });
  if (hold.rendering) return t("lead.hold.rendering", { defaultValue: "Do the rest has a render running." });
  if (hold.waiting) return t("lead.hold.waiting", { defaultValue: "Do the rest is waiting for your OK on Overview." });
  return t("lead.hold.working", { defaultValue: "Do the rest is working." });
}

/** Why the buttons are off, as text on the tab (the status line above it says what the lead is doing). */
export function LeadHoldNote() {
  const { t } = useTranslation("studio");
  const hold = useLeadHold();
  if (!hold) return null;
  return (
    <p className="lead-hold-note" role="note">
      {t("lead.hold.note", { defaultValue: "While Do the rest works, making, exporting and loading a chat model are off. You can still edit text, order and cast." })}
    </p>
  );
}
