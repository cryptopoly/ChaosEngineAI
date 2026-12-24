/**
 * The words for a pause (D0230): one short sentence for the run's status card, never the run's own text.
 */
import type { useTranslation } from "react-i18next";
import { RESOLUTION_ALIAS } from "../formatLogic";
import type { LeadPause } from "./leadPause";

type T = ReturnType<typeof useTranslation>["t"];

export const sizeName = (key: string) => RESOLUTION_ALIAS[key as keyof typeof RESOLUTION_ALIAS] ?? key;

export interface PauseFacts {
  /** The film's size key ("1080p"). */
  size: string;
  /** job_stalled: minutes without progress. */
  minutes?: number;
  /** length_off: the shots added up, and the length the film is to have. */
  seconds?: number;
  target?: number | null;
}

/** The status line: after "Do the rest · Clips ·". */
export function pauseShort(t: T, pause: LeadPause, facts: PauseFacts): string {
  const size = sizeName(facts.size);
  switch (pause.kind) {
    case "size": return t("lead.pause.short.size", { defaultValue: "Paused: {size} does not fit.", size });
    case "reload":
      return pause.fix === "reload"
        ? t("lead.pause.short.reload", { defaultValue: "Paused: the chat model did not load again." })
        : t("lead.pause.short.reloaded", { defaultValue: "Paused: the chat model is loaded again." });
    case "notLoaded": return t("lead.pause.short.notLoaded", { defaultValue: "Paused: the chat model is not loaded." });
    case "noModel": return t("lead.pause.short.noModel", { defaultValue: "Paused: no chat model is installed." });
    case "full": return t("lead.pause.short.full", { defaultValue: "Paused: the conversation is full." });
    case "stopped": return t("lead.pause.short.stopped", { defaultValue: "Paused: you stopped it." });
    case "message": return t("lead.pause.short.message", { defaultValue: "Paused to read your message." });
    case "restart": return t("lead.pause.short.restart", { defaultValue: "Paused: the app was closed." });
    case "time": return t("lead.pause.short.time", { defaultValue: "Paused: the time you allowed ran out." });
    case "declined": return t("lead.pause.short.declined", { defaultValue: "Paused: you declined the plan." });
    case "unanswered": return t("lead.pause.short.unanswered", { defaultValue: "Paused: a plan was not answered." });
    case "long": return t("lead.pause.short.long", { defaultValue: "Paused: it has worked for a long while." });
    case "stuck": return t("lead.pause.short.stuck", { defaultValue: "Paused: the writer is stuck." });
    case "owner": return t("lead.pause.short.owner", { defaultValue: "Paused: it needs your decision." });
    case "stalled": return t("lead.pause.short.stalled", { defaultValue: "Paused: a render stopped moving." });
    case "failed": return t("lead.pause.short.failed", { defaultValue: "Paused: the chat model failed." });
    case "solved": return t("flow.rest.pauseWhy.solved", { defaultValue: "Paused: what stopped it is done now. Carry on with the rest." });
    case "length": return t("flow.rest.pauseWhy.length", {
      defaultValue: "Paused: the shots add up to {seconds} s, but the film is to be {target} s. Change the shots’ lengths on Shots, or the film’s length on Overview.",
      seconds: facts.seconds ?? 0, target: facts.target ?? 0,
    });
    case "step": return t("flow.rest.pauseShort", { defaultValue: "Paused: a step could not be done." });
    default: return t("lead.pause.short.other", { defaultValue: "Paused." });
  }
}
