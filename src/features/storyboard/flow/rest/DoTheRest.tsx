/**
 * "Do the rest for me" in the project header (WP9): one press starts the rest's run (the lead's run with a narrower
 * job: the steps not done, in order, the first picture of each, a stop before Export). While it runs the control shows
 * the step it is at and Stop; the line under the steps says more (`lead/LeadStatusLine.tsx`). A stopped run carries on
 * from the same button.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { RestStepId } from "../../../../api/storyboardLead";
import { CloseIcon } from "../../../../components/icons/ActionIcons";
import { pickFor } from "../../lead/LeadWork";
import type { UseLeadResult } from "../../lead/useLead";
import { PenIcon } from "../style/FlowIcons";
import { restControl, restHours } from "./restLogic";
import "./rest.css";

export interface DoTheRestProps {
  projectId: string;
  lead: UseLeadResult;
  /** The steps' names, as on the step bar. */
  stepNames: Record<RestStepId, string>;
  /** Another job holds the project (a save in flight). */
  busy?: boolean;
}

export function DoTheRest({ projectId, lead, stepNames, busy = false }: DoTheRestProps) {
  const { t } = useTranslation("studio");
  // The refusal of the last press (the backend's sentence: no chat model, the lead at work), shown here.
  const [tried, setTried] = useState(false);
  const problem = tried ? lead.error : null;
  const control = restControl(lead.lead);

  async function begin() {
    lead.clearError();
    setTried(!(await lead.doTheRest(restHours(lead.lead, pickFor(projectId).hours))));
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
  const off = control.kind !== "start" || busy || lead.busy;
  const title = control.kind === "done"
    ? t("flow.rest.nothingLeft", { defaultValue: "Every step before Export is done." })
    : control.kind === "lead"
      ? t("flow.rest.leadAtWork", { defaultValue: "The lead is at work on this film." })
      : t("flow.rest.title", { defaultValue: "Runs the steps that are not done yet, in order, and takes the first picture of each. Stops before Export." });
  return (
    <span className="flow-rest" data-testid="do-the-rest">
      <button type="button" className="secondary-button project-shell__do-rest" disabled={off} title={title} onClick={() => void begin()}>
        <PenIcon />
        {t("flow.doTheRest", { defaultValue: "Do the rest for me" })}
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
    </span>
  );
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
