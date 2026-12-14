/**
 * FU-191, D0230: the pieces of Keep going the thread still shows. The app's own steps in a lead's thread (and in an
 * old Studio thread in Chat) carry the eyebrow; `stopReason` is the plain sentence for why a run stopped.
 */
import { useTranslation } from "react-i18next";
import type { KeepGoingRun } from "../../types";
import { KEEP_GOING_STOP_CODES } from "./keepGoing";

export function KeepGoingIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
      <path d="M17 2l4 4-4 4" />
      <path d="M3 11v-1a4 4 0 0 1 4-4h14" />
      <path d="M7 22l-4-4 4-4" />
      <path d="M21 13v1a4 4 0 0 1-4 4H3" />
    </svg>
  );
}

/** The label on a nudge in the thread: written by the app, not by the user. */
export function KeepGoingEyebrow({ nudge, cap }: { nudge?: number | null; cap?: number | null }) {
  const { t } = useTranslation("chat");
  return (
    <span className="keep-going-eyebrow">
      <KeepGoingIcon />
      {typeof nudge === "number" && typeof cap === "number"
        ? t("keepGoing.thread.labelCount", { n: nudge, cap, defaultValue: "Keep going: app message {n} of {cap}" })
        : t("keepGoing.thread.label", { defaultValue: "Keep going: app message" })}
    </span>
  );
}

type T = ReturnType<typeof useTranslation>["t"];

export function stopReason(t: T, run: KeepGoingRun): string {
  const code = run.stopCode ?? "";
  if (!(KEEP_GOING_STOP_CODES as readonly string[]).includes(code)) return run.stopReason ?? "";
  return t(`keepGoing.stop.${code}`, {
    cap: run.cap,
    minutes: run.stallMinutes ?? 20,
    detail: run.stopDetail ?? "",
    defaultValue: run.stopReason ?? code,
  });
}
