/**
 * The small Project lead card on Plan and the Board (D0230), where the Direction chat used to be: the lead's last
 * line, its status, and a box that sends to the one lead thread and opens the Overview. One conversation per film.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { SendIcon } from "../../../components/icons/ActionIcons";
import { leadSentence } from "./LeadStatusLine";
import { lastLeadLine, type LeadStatus } from "./leadStatus";
import type { UseLeadResult } from "./useLead";

export interface AskLeadCardProps {
  lead: UseLeadResult;
  status: LeadStatus;
  onOpenLead: () => void;
}

export function AskLeadCard({ lead, status, onOpenLead }: AskLeadCardProps) {
  const { t } = useTranslation("studio");
  const { t: tChat } = useTranslation("chat");
  const [text, setText] = useState("");
  const last = lastLeadLine(lead.messages);
  const sentence = status.state === "idle"
    ? t("lead.card.idle", { defaultValue: "The lead is idle." })
    : leadSentence(t, tChat, status, lead.lead?.run ?? null);
  const resting = status.state === "rendering" && status.resting;

  async function send() {
    const message = text.trim();
    if (!message || lead.busy) return;
    if (await lead.send(message)) {
      setText("");
      onOpenLead();
    }
  }

  return (
    <section className="lead-card" aria-labelledby="lead-card-title">
      <header className="lead-card__header">
        <h3 id="lead-card-title">{t("lead.title", { defaultValue: "Project lead" })}</h3>
        <button type="button" className="link-button" onClick={onOpenLead}>
          {t("lead.card.open", { defaultValue: "Open the conversation" })}
        </button>
      </header>
      <p className="lead-card__status" role="status">{sentence}</p>
      {last ? <p className="lead-card__last">{last}</p> : null}
      <form className="lead-card__ask" onSubmit={(event) => { event.preventDefault(); void send(); }}>
        <label className="sr-only" htmlFor="lead-card-ask">{t("lead.card.ask", { defaultValue: "Ask the lead" })}</label>
        <input id="lead-card-ask" type="text" value={text} disabled={resting}
          placeholder={resting
            ? t("lead.card.resting", { defaultValue: "The lead is resting while a render runs." })
            : t("lead.card.ask", { defaultValue: "Ask the lead" })}
          onChange={(event) => setText(event.target.value)} />
        <button type="submit" className="secondary-button" disabled={resting || lead.busy || !text.trim()}
          aria-label={t("lead.reply.send", { defaultValue: "Send to the lead" })}>
          <SendIcon />
        </button>
      </form>
      {lead.error ? <p className="callout error" role="alert">{lead.error}</p> : null}
    </section>
  );
}
