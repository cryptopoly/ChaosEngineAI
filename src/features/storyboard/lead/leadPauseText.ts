/**
 * The words for a pause (D0230): a short one for the status line and the full sentence for the lead column, so the
 * reason is said once in each place and never as the run's own text.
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
}

/** The status line: after "Lead ·". */
export function pauseShort(t: T, pause: LeadPause, facts: PauseFacts): string {
  const size = sizeName(facts.size);
  switch (pause.kind) {
    case "size": return t("lead.pause.short.size", { defaultValue: "Paused: {size} does not fit.", size });
    case "reload":
      return pause.fix === "reload"
        ? t("lead.pause.short.reload", { defaultValue: "Paused: the chat model did not load again." })
        : t("lead.pause.short.reloaded", { defaultValue: "Paused: the chat model is loaded again." });
    case "full": return t("lead.pause.short.full", { defaultValue: "Paused: the conversation is full." });
    case "stopped": return t("lead.pause.short.stopped", { defaultValue: "Paused: you stopped it." });
    case "message": return t("lead.pause.short.message", { defaultValue: "Paused to read your message." });
    case "restart": return t("lead.pause.short.restart", { defaultValue: "Paused: the app was closed." });
    case "time": return t("lead.pause.short.time", { defaultValue: "Paused: the time you allowed ran out." });
    case "declined": return t("lead.pause.short.declined", { defaultValue: "Paused: you declined the plan." });
    case "unanswered": return t("lead.pause.short.unanswered", { defaultValue: "Paused: a plan was not answered." });
    case "long": return t("lead.pause.short.long", { defaultValue: "Paused: it has worked for a long while." });
    case "stuck": return t("lead.pause.short.stuck", { defaultValue: "Paused: the lead is stuck." });
    case "owner": return t("lead.pause.short.owner", { defaultValue: "Paused: it needs your decision." });
    case "stalled": return t("lead.pause.short.stalled", { defaultValue: "Paused: a render stopped moving." });
    case "failed": return t("lead.pause.short.failed", { defaultValue: "Paused: the chat model failed." });
    case "step": return t("flow.rest.pauseShort", { defaultValue: "Paused: a step could not be done." });
    default: return t("lead.pause.short.other", { defaultValue: "Paused." });
  }
}

/** The lead column: one plain sentence. */
export function pauseFull(t: T, pause: LeadPause, facts: PauseFacts): string {
  const size = sizeName(facts.size);
  switch (pause.kind) {
    case "size":
      return pause.model
        ? t("lead.pause.full.size", { defaultValue: "{model} cannot make {size} clips on this computer, so the lead stopped.", model: pause.model, size })
        : t("lead.pause.full.sizePlain", { defaultValue: "{size} clips do not fit on this computer, so the lead stopped.", size });
    case "reload":
      return pause.fix === "reload"
        ? t("lead.pause.full.reload", { defaultValue: "The chat model could not be loaded again after the render. Everything made so far is saved." })
        : t("lead.pause.full.reloaded", { defaultValue: "The chat model is loaded again. The lead can carry on." });
    case "full": return t("lead.pause.full.full", { defaultValue: "This conversation is full. The film is saved, and a fresh thread goes on from it." });
    case "stopped": return t("lead.pause.full.stopped", { defaultValue: "You stopped the lead. Everything made so far is saved." });
    case "message": return t("lead.pause.full.message", { defaultValue: "The lead paused to read your message." });
    case "restart": return t("lead.paused.restart", { defaultValue: "The app closed while the lead was working. Everything made so far is saved." });
    case "time": return t("lead.pause.full.time", { defaultValue: "The time you allowed has run out." });
    case "declined": return t("lead.pause.full.declined", { defaultValue: "You declined the plan. Tell the lead what to change, or carry on." });
    case "unanswered": return t("lead.pause.full.unanswered", { defaultValue: "A plan waited for your answer, so nothing was made." });
    case "long": return t("lead.pause.full.long", { defaultValue: "The lead has worked for a long while without finishing. Look at the film, then carry on." });
    case "stuck": return t("lead.pause.full.stuck", { defaultValue: "The lead is stuck: it kept trying the same thing and nothing changed. Tell it what to do differently, or carry on." });
    case "owner": return t("lead.pause.full.owner", { defaultValue: "The lead wanted to change the film's size or models. Those are yours: change them in Film setup, or tell the lead to go on as it is." });
    case "stalled": return t("lead.pause.full.stalled", { defaultValue: "A render made no progress for {minutes} minutes, so the lead stopped.", minutes: facts.minutes ?? 20 });
    case "failed": return t("lead.pause.full.failed", { defaultValue: "The chat model failed to answer. Everything made so far is saved." });
    case "step": return t("flow.rest.pauseFull", { defaultValue: "A step could not be done, so Do the rest stopped. Everything made so far is saved." });
    default: return t("lead.pause.full.other", { defaultValue: "The lead paused. Everything made so far is saved." });
  }
}
