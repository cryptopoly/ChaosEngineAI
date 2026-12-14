/**
 * How the lead works (D0230): the owner chooses before every new run whether it keeps going by itself for some hours
 * or asks before each step. `LeadWorkChoice` is the question above Start; `LeadWorkLine` says the choice in the
 * panel's header while the lead works or is paused, with Change beside it. The choice is the `grant` and `hours` of
 * the lead's start and grant routes.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { LeadGrant } from "../../../api/storyboardLead";
import { KEEP_GOING_DEFAULT_HOURS, KEEP_GOING_MAX_HOURS, clampHours, formatTimeLeft } from "../../chat/keepGoing";

export interface LeadWorkPick {
  mode: LeadGrant | null;
  hours: number;
}

// What was picked for a project's next run, kept while the app is open so a look at another tab does not lose it.
const picks = new Map<string, LeadWorkPick>();
export const pickFor = (projectId: string): LeadWorkPick => picks.get(projectId) ?? { mode: null, hours: KEEP_GOING_DEFAULT_HOURS };
export function rememberPick(projectId: string, pick: LeadWorkPick | null): void {
  if (pick) picks.set(projectId, pick);
  else picks.delete(projectId);
}

export interface LeadWorkChoiceProps {
  value: LeadGrant | null;
  hours: number;
  /** The chat model is unloaded for each of this film's renders, so asking each time costs a reload. */
  suggested: boolean;
  busy: boolean;
  /** Radio group name, so two groups on one page stay apart. */
  name?: string;
  onChange: (mode: LeadGrant) => void;
  onHours: (hours: number) => void;
}

export function LeadWorkChoice({ value, hours, suggested, busy, name = "lead-work", onChange, onHours }: LeadWorkChoiceProps) {
  const { t } = useTranslation("studio");
  return (
    <fieldset className="lead-work" disabled={busy}>
      <legend className="eyebrow">{t("lead.work.title", { defaultValue: "How should the lead work?" })}</legend>
      <div className={`lead-work__choice${value === "auto" ? " active" : ""}`}>
        <label className="lead-work__pick">
          <input type="radio" name={name} checked={value === "auto"} onChange={() => onChange("auto")} />
          <span className="lead-work__text">
            <strong>{t("lead.work.auto.name", { defaultValue: "Keep going by itself" })}</strong>
            {suggested ? <span className="badge lead-work__suggested">{t("lead.work.suggested", { defaultValue: "Suggested on this computer" })}</span> : null}
            <span className="muted-text">
              {t("lead.work.auto.text", {
                defaultValue: "It makes the film without asking before each step, for up to {hours, plural, one {# hour} other {# hours}}. You can stop it at any time.",
                hours: clampHours(hours),
              })}
            </span>
            {suggested ? (
              <span className="muted-text">
                {t("lead.work.suggestedWhy", {
                  defaultValue: "The chat model is unloaded for each render and loaded again after it, so waiting for your OK each time adds up.",
                })}
              </span>
            ) : null}
          </span>
        </label>
        <label className="lead-panel__hours">
          {t("lead.paused.hoursLabel", { defaultValue: "Hours" })}
          <input type="number" className="text-input" min={1} max={KEEP_GOING_MAX_HOURS} value={hours} onChange={(e) => onHours(Number(e.target.value))} />
        </label>
      </div>
      <div className={`lead-work__choice${value === "manual" ? " active" : ""}`}>
        <label className="lead-work__pick">
          <input type="radio" name={name} checked={value === "manual"} onChange={() => onChange("manual")} />
          <span className="lead-work__text">
            <strong>{t("lead.work.manual.name", { defaultValue: "Ask me first" })}</strong>
            <span className="muted-text">
              {t("lead.work.manual.text", { defaultValue: "It shows you each step and waits for your OK before anything renders." })}
            </span>
          </span>
        </label>
      </div>
    </fieldset>
  );
}

export interface LeadWorkLineProps {
  mode: LeadGrant;
  /** Time left of "Keep going by itself"; null when the lead is paused or the time is not known. */
  secondsLeft: number | null;
  hours: number;
  suggested: boolean;
  busy: boolean;
  /** Apply another choice: at once while the lead works, at the next Carry on while it is paused. */
  onApply: (mode: LeadGrant, hours: number) => void;
}

export function LeadWorkLine({ mode, secondsLeft, hours, suggested, busy, onApply }: LeadWorkLineProps) {
  const { t } = useTranslation("studio");
  const [changing, setChanging] = useState<LeadWorkPick | null>(null);
  const left = secondsLeft !== null && secondsLeft > 0 ? formatTimeLeft(secondsLeft) : null;
  const text = mode === "auto"
    ? left
      ? t("lead.work.line.autoLeft", {
          defaultValue: "Keeps going by itself, {h, plural, =0 {} other {# h }}{m, plural, =0 {} other {# min }}left",
          h: left.hours,
          m: left.minutes,
        })
      : t("lead.work.line.auto", { defaultValue: "Keeps going by itself" })
    : t("lead.work.line.manual", { defaultValue: "Asks you first" });
  return (
    <div className="lead-work-line">
      <p className="muted-text">
        <span data-work={mode}>{text}</span>
        {changing ? null : (
          <>
            {" · "}
            <button type="button" className="lead-link" onClick={() => setChanging({ mode, hours })}>
              {t("lead.work.change", { defaultValue: "Change" })}
            </button>
          </>
        )}
      </p>
      {changing ? (
        <div className="lead-work-line__change">
          <LeadWorkChoice value={changing.mode} hours={changing.hours} suggested={suggested} busy={busy} name="lead-work-change"
            onChange={(next) => setChanging({ ...changing, mode: next })} onHours={(h) => setChanging({ ...changing, hours: h })} />
          <div className="lead-panel__carry">
            <button type="button" className="primary-button" disabled={busy || changing.mode === null}
              onClick={() => { onApply(changing.mode as LeadGrant, clampHours(changing.hours)); setChanging(null); }}>
              {t("lead.work.use", { defaultValue: "Use this" })}
            </button>
            <button type="button" className="secondary-button" onClick={() => setChanging(null)}>
              {t("storyboard.cancel", { defaultValue: "Cancel" })}
            </button>
          </div>
        </div>
      ) : null}
    </div>
  );
}
