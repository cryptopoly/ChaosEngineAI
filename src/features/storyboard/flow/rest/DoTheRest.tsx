/**
 * "Do the rest for me" in the project header (WP9): a press opens the confirm dialog (design review B1: the steps
 * left, their models and times, the hours renders are approved for), and its Start begins the rest's run (the lead's
 * run with a narrower job: the steps not done, in order, the first picture of each, a stop before Export). While it
 * runs the control shows the step it is at and Stop; the card under the step line says more
 * (`lead/LeadStatusLine.tsx`). Beside it, the writer's chip: the chat model that writes, or "No writer".
 */
import { useContext, useId, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { LeadReady, RestStepId } from "../../../../api/storyboardLead";
import { CloseIcon } from "../../../../components/icons/ActionIcons";
import type { StoryboardProject } from "../../../../types";
import type { UseLeadResult } from "../../lead/useLead";
import { OffReason } from "../../OffReason";
import type { PlanChatDeps } from "../../planChatDeps";
import type { ProjectAppTab } from "../../ProjectShell";
import { OpenFilmSettings, refusalText } from "../../WaitingModelHelp";
import { PenIcon } from "../style/FlowIcons";
import { RestDialog } from "./RestDialog";
import { restControl, restHours } from "./restLogic";
import "./rest.css";

export interface DoTheRestProps {
  lead: UseLeadResult;
  /** The steps' names, as on the step bar. */
  stepNames: Record<RestStepId, string>;
  /** Another job holds the project (a save in flight). */
  busy?: boolean;
  project: StoryboardProject | null;
  ready: LeadReady | null;
  chat: PlanChatDeps;
  onOpenAppTab?: (tab: ProjectAppTab, search?: string) => void;
}

/** The writer's state in the header: the loaded chat model, or "No writer". */
export function WriterChip({ model }: { model: string | null | undefined }) {
  const { t } = useTranslation("studio");
  return (
    <span className={`flow-writer-chip${model ? "" : " flow-writer-chip--none"}`} data-testid="writer-chip"
      title={t("flow.rest.writerChipTitle", { defaultValue: "The chat model, used as a writer when you ask." })}>
      <span className="flow-writer-chip__dot" aria-hidden="true" />
      <span className="flow-writer-chip__label">
        {model
          ? t("flow.rest.writerChip", { defaultValue: "Writer: {model}", model })
          : t("flow.rest.noWriter", { defaultValue: "No writer" })}
      </span>
    </span>
  );
}

export function DoTheRest({ lead, stepNames, busy = false, project, ready, chat, onOpenAppTab }: DoTheRestProps) {
  const { t } = useTranslation("studio");
  const whyId = useId();
  // The refusal of the last start (the backend's sentence: no chat model, the lead at work), shown here.
  const [tried, setTried] = useState(false);
  const [asking, setAsking] = useState(false);
  const problem = tried && lead.error ? refusalText(lead.error, ready) : null;
  const control = restControl(lead.lead);
  const hours = restHours(lead.lead);

  async function begin() {
    setAsking(false);
    lead.clearError();
    setTried(!(await lead.doTheRest(hours)));
  }

  if (control.kind === "running") {
    const step = control.step ? stepNames[control.step] : null;
    return (
      <span className="flow-rest flow-rest--running" data-testid="do-the-rest">
        <span className="flow-rest__chip" role="status">
          <span className="flow-rest__dot" aria-hidden="true" />
          {step
            ? t("flow.rest.doing", { defaultValue: "Doing the rest · {step}", step })
            : t("flow.rest.doingPlain", { defaultValue: "Doing the rest" })}
        </span>
        <button type="button" className="secondary-button" disabled={lead.busy} onClick={() => void lead.stop()}>
          {t("flow.rest.stop", { defaultValue: "Stop" })}
        </button>
      </span>
    );
  }
  // A blank film (no brief, no shots) has nothing to make the rest from (B1533 m13).
  const blank = control.kind === "start" && Boolean(project && !project.plan?.brief?.trim() && project.shots.length === 0 && !project.song);
  const off = control.kind !== "start" || busy || lead.busy || blank;
  const title = blank
    ? t("flow.rest.needsBrief", { defaultValue: "Write the brief on Overview first: the rest is made from it." })
    : control.kind === "done"
    ? t("flow.rest.nothingLeft", { defaultValue: "Every step before Export is done." })
    : control.kind === "lead"
      ? t("flow.rest.leadAtWork", { defaultValue: "The lead is at work on this film." })
      : t("flow.rest.title", { defaultValue: "Runs the steps that are not done yet, in order, and takes the first picture of each. Stops before Export." });
  // Why it is off, on the page and short (STUDIO-1): the header has room for a few words, the tooltip keeps the sentence.
  const why = blank
    ? t("flow.rest.whyBrief", { defaultValue: "Write the brief first" })
    : control.kind === "done"
      ? t("flow.rest.whyDone", { defaultValue: "Nothing left before Export" })
      : control.kind === "lead"
        ? t("flow.rest.whyLead", { defaultValue: "The lead is at work" })
        : null;
  return (
    <span className="flow-rest" data-testid="do-the-rest">
      {off ? <OffReason id={whyId} text={why} testId="do-the-rest-why" /> : null}
      {/* At phone width the label is "Do the rest" (polish review M5); the button's name stays the full one. */}
      <button type="button" className="secondary-button project-shell__do-rest" disabled={off} title={title}
        aria-label={t("flow.doTheRest", { defaultValue: "Do the rest for me" })} aria-describedby={off && why ? whyId : undefined}
        onClick={() => { setTried(false); setAsking(true); }}>
        <PenIcon />
        <span className="flow-rest__long" aria-hidden="true">{t("flow.doTheRest", { defaultValue: "Do the rest for me" })}</span>
        <span className="flow-rest__short" aria-hidden="true">{t("flow.doTheRestShort", { defaultValue: "Do the rest" })}</span>
      </button>
      {problem ? (
        <span className="flow-rest__problem" role="alert">
          {problem}
          <button type="button" className="flow-rest__dismiss" aria-label={t("storyboard.dismiss", { defaultValue: "Dismiss" })}
            onClick={() => { setTried(false); lead.clearError(); }}>
            <CloseIcon aria-hidden="true" />
          </button>
        </span>
      ) : null}
      {asking && project ? (
        <LeaveDialog close={() => setAsking(false)}>
        <RestDialog project={project} rest={lead.lead?.rest} stepNames={stepNames} ready={ready} chat={chat} hours={hours}
          busy={lead.busy} onOpenAppTab={onOpenAppTab} onStart={() => void begin()} onCancel={() => setAsking(false)} />
        </LeaveDialog>
      ) : null}
    </span>
  );
}

/** The dialog would cover Overview: a button in it that leads there closes it first. */
function LeaveDialog({ close, children }: { close: () => void; children: ReactNode }) {
  const open = useContext(OpenFilmSettings);
  return <OpenFilmSettings.Provider value={open && (() => { close(); open(); })}>{children}</OpenFilmSettings.Provider>;
}

/** The small "Writer's pick" mark on a candidate, picture, clip or music take "Do the rest for me" picked. */
export function WriterPick() {
  const { t } = useTranslation("studio");
  return (
    <span className="badge flow-writer-pick" data-testid="writer-pick"
      title={t("flow.rest.writerPickTitle", { defaultValue: "Picked by Do the rest for me. Pick another to change it." })}>
      <PenIcon width={11} height={11} />
      {t("flow.rest.writerPick", { defaultValue: "Writer's pick" })}
    </span>
  );
}
