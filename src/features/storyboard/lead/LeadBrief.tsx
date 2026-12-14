/**
 * The brief on the lead's setup (D0230): the saved brief with Edit, or, for a project without one (an older or a
 * by-hand project), a box to write it. Saving is an ordinary project edit.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";

export interface LeadBriefProps {
  brief: string;
  /** Offered when no brief is saved: an old Studio chat's first message. */
  suggestion?: string;
  busy: boolean;
  onSave: (brief: string) => Promise<boolean>;
}

export function LeadBrief({ brief, suggestion = "", busy, onSave }: LeadBriefProps) {
  const { t } = useTranslation("studio");
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(brief || suggestion);
  const open = editing || !brief;

  async function save() {
    const next = text.trim();
    if (!next || next === brief) return setEditing(false);
    if (await onSave(next)) setEditing(false);
  }

  return (
    <section aria-labelledby="lead-brief-title">
      <h4 id="lead-brief-title" className="eyebrow">
        {brief ? t("lead.setup.brief", { defaultValue: "Your brief" }) : t("lead.setup.tell", { defaultValue: "Tell the lead what this film is" })}
      </h4>
      {open ? (
        <form className="lead-brief" onSubmit={(event) => { event.preventDefault(); void save(); }}>
          <textarea className="text-area" rows={3} value={text} aria-labelledby="lead-brief-title" maxLength={4000}
            placeholder={t("lead.setup.briefPlaceholder", { defaultValue: "What happens, who is in it, how it should look and sound, how long." })}
            onChange={(event) => setText(event.target.value)} />
          <div className="lead-brief__actions">
            <button type="submit" className="secondary-button" disabled={busy || !text.trim()}>
              {t("lead.setup.saveBrief", { defaultValue: "Save the brief" })}
            </button>
            {brief ? (
              <button type="button" className="lead-link" onClick={() => { setText(brief); setEditing(false); }}>
                {t("lead.setup.cancelBrief", { defaultValue: "Cancel" })}
              </button>
            ) : (
              <span className="muted-text">
                {t("lead.setup.noBrief", { defaultValue: "Without a brief the lead goes on from the film as it is: it makes what is missing." })}
              </span>
            )}
          </div>
        </form>
      ) : (
        <>
          <p className="lead-setup__brief" tabIndex={0}>{brief}</p>
          <button type="button" className="lead-link" onClick={() => { setText(brief); setEditing(true); }}>
            {t("lead.setup.editBrief", { defaultValue: "Edit the brief" })}
          </button>
        </>
      )}
    </section>
  );
}
