/**
 * The small Project lead card on Plan and the Board (D0230), where the Direction chat used to be: the lead's last
 * line, its status, and a box that sends to the one lead thread and opens the Overview. One conversation per film.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { leadStarted } from "./leadGate";
import { leadSentence } from "./LeadStatusLine";
import type { LeadPause } from "./leadPause";
import type { PauseFacts } from "./leadPauseText";
import { lastLeadLine, type LeadStatus } from "./leadStatus";
import { afterSend, type UseLeadResult } from "./useLead";

export interface AskLeadCardProps {
  lead: UseLeadResult;
  status: LeadStatus;
  pause: LeadPause | null;
  facts: PauseFacts;
  onOpenLead: () => void;
}

export function AskLeadCard({ lead, status, pause, facts, onOpenLead }: AskLeadCardProps) {
  const { t } = useTranslation("studio");
  const [text, setText] = useState("");
  const last = lastLeadLine(lead.messages);
  const sentence = status.state === "idle"
    ? t("lead.card.idle", { defaultValue: "The lead is idle." })
    : leadSentence(t, status, pause, facts);
  const resting = status.state === "rendering" && status.resting;
  // A message sent while the lead rests is kept and delivered when the model is back, so only this turns the box off.
  // No lead yet: there is nobody to ask. The setup and Start are on Overview.
  const started = leadStarted(lead.lead);

  async function send() {
    const message = text.trim();
    if (!message || lead.busy) return;
    if (await lead.send(message)) {
      setText((now) => afterSend(now, text));
      onOpenLead();
    }
  }

  return (
    <section className="lead-card" aria-labelledby="lead-card-title">
      <header className="lead-card__header">
        <h3 id="lead-card-title">{t("lead.title", { defaultValue: "Project lead" })}</h3>
        {started ? (
          <button type="button" className="lead-link" onClick={onOpenLead}>
            {t("lead.card.open", { defaultValue: "Open the conversation" })}
          </button>
        ) : null}
      </header>
      {started ? <p className="lead-card__status" role="status">{sentence}</p> : (
        <p className="lead-card__status">
          <button type="button" className="lead-link" onClick={onOpenLead}>
            {t("lead.card.startFirst", { defaultValue: "Start the lead on Overview first" })}
          </button>
        </p>
      )}
      {last ? <p className="lead-card__last">{last}</p> : null}
      <form className="lead-card__ask" onSubmit={(event) => { event.preventDefault(); void send(); }}>
        <label className="sr-only" htmlFor="lead-card-ask">{t("lead.card.ask", { defaultValue: "Ask the lead" })}</label>
        <input id="lead-card-ask" type="text" className="text-input" value={text} disabled={!started}
          placeholder={resting
            ? t("lead.card.restingKept", { defaultValue: "The lead reads this when its render is done" })
            : t("lead.card.ask", { defaultValue: "Ask the lead" })}
          onChange={(event) => setText(event.target.value)} />
        <button type="submit" className="secondary-button" disabled={!started || lead.busy || !text.trim()}
          title={t("lead.reply.send", { defaultValue: "Send to the lead" })}>
          {t("lead.reply.sendShort", { defaultValue: "Send" })}
        </button>
      </form>
      {lead.error ? <p className="callout error" role="alert">{lead.error}</p> : null}
    </section>
  );
}
