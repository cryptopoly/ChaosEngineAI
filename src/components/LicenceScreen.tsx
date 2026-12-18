/**
 * The licence modal for gated or restricted models. The bullet lines and
 * the note come from the catalog entry (props), never from this file, so a
 * changed licence is a catalog change.
 *
 * Gated and not yet accepted: Read / Open on Hugging Face, Not now,
 * I have accepted. ``acceptInApp`` and not yet accepted: the same without the Hugging Face step, and Accept. Anything else (already accepted, or not gated): a plain
 * notice with OK only. Escape = Not now; focus stays inside the dialog and returns to the opener.
 *
 * ``territory`` (D-76): a model licensed only outside some territories. The screen lists the excluded
 * territories, links the full licence and needs the user to pick one exact statement before Confirm is enabled:
 * the territory statement, or (D0099) that they hold the licensor's written authorisation. Both accept the licence.
 * ``onAccept`` gets the sentence picked. The app does not check where the user is; the screen says so.
 */
import { useId, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useDialogFocus } from "../hooks/useDialogFocus";
import { backdropDismiss } from "../utils/backdropDismiss";
import type { ModelLicence } from "./LicenceChip";

export interface TerritoryTerms {
  /** Where the licence does not apply, in one list ("European Union", "United Kingdom", ...). */
  excludedTerritories: string[];
  /** The exact territory statement; sent back to the backend unchanged when picked. */
  confirmSentence: string;
  /** The exact written-authorisation statement, offered beside the territory one (D0099). */
  authorisationSentence?: string;
  /** The current licence page, shown beside the pinned one (the acceptable use policy can change). */
  liveLicenceUrl?: string;
}

export interface LicenceScreenProps {
  entry: { name: string };
  licence: ModelLicence;
  accepted: boolean;
  /** With a territory statement, the exact sentence the user picked. */
  onAccept: (sentence?: string) => void;
  onDismiss: () => void;
  onOpenHub: () => void;
  onOpenFull: () => void;
  /** Opens ``territory.liveLicenceUrl``. */
  onOpenLive?: () => void;
  territory?: TerritoryTerms;
  /** Shown under the tick when saving the statement failed. */
  error?: string | null;
}

export function LicenceScreen({
  entry, licence, accepted, onAccept, onDismiss, onOpenHub, onOpenFull, onOpenLive, territory, error,
}: LicenceScreenProps) {
  const { t } = useTranslation("studio");
  const titleId = useId();
  const descId = useId();
  const tickId = useId();
  const dialogRef = useRef<HTMLDivElement>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const statements = territory
    ? [territory.confirmSentence, territory.authorisationSentence].filter((s): s is string => Boolean(s))
    : [];
  const needsTerritory = Boolean(territory) && !accepted;
  const needsAccept = (licence.gated || Boolean(licence.acceptInApp)) && !accepted && !territory;
  const lines = licence.summaryLines ?? [];
  useDialogFocus(dialogRef, { onEscape: onDismiss });

  return (
    <div className="modal-overlay" role="presentation" {...backdropDismiss(onDismiss)}>
      <div
        ref={dialogRef}
        className="modal-content licence-screen"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={descId}
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <h3 id={titleId}>{entry.name}</h3>
          <p id={descId}>{licence.name}</p>
        </div>
        <div className="modal-body">
          {lines.length > 0 ? (
            <div className="licence-screen__terms">
              <strong>{t("licence.screen.asks", { defaultValue: "What this licence asks of you" })}</strong>
              <ul>
                {lines.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
            </div>
          ) : null}
          {needsTerritory && territory ? (
            <div className="licence-screen__territory">
              <p>
                {t("territoryGate.screen.excluded", {
                  defaultValue: "Not licensed for use in: {territories}.",
                  territories: territory.excludedTerritories.join(", "),
                })}
              </p>
              <p className="muted-text">
                {t("territoryGate.screen.noLookup", {
                  defaultValue: "ChaosEngineAI does not check where you are. Your tick is your own statement.",
                })}
              </p>
              <div className="button-row">
                <button type="button" className="secondary-button" onClick={onOpenFull}>
                  {t("licence.screen.readFull", { defaultValue: "Read the full licence" })}
                </button>
                {territory.liveLicenceUrl && onOpenLive ? (
                  <button type="button" className="secondary-button" onClick={onOpenLive}>
                    {t("licence.screen.readLive", { defaultValue: "Read the current licence on Hugging Face" })}
                  </button>
                ) : null}
              </div>
              {statements.length > 1 ? (
                <fieldset className="licence-screen__statements">
                  <legend>
                    {t("territoryGate.screen.pickOne", {
                      defaultValue: "Confirm the statement that is true for you. Both accept the licence.",
                    })}
                  </legend>
                  {statements.map((sentence, index) => (
                    <label key={sentence} className="licence-screen__tick" htmlFor={`${tickId}-${index}`}>
                      <input
                        id={`${tickId}-${index}`}
                        type="radio"
                        name={tickId}
                        checked={picked === sentence}
                        onChange={() => setPicked(sentence)}
                      />
                      <span>{sentence}</span>
                    </label>
                  ))}
                </fieldset>
              ) : (
                <label className="licence-screen__tick" htmlFor={tickId}>
                  <input
                    id={tickId}
                    type="checkbox"
                    checked={picked === territory.confirmSentence}
                    onChange={(event) => setPicked(event.target.checked ? territory.confirmSentence : null)}
                  />
                  <span>{territory.confirmSentence}</span>
                </label>
              )}
              {error ? (
                <p className="voice-error" role="alert">
                  {error}
                </p>
              ) : null}
            </div>
          ) : null}
          {licence.note ? <p className="muted-text">{licence.note}</p> : null}
          {needsAccept && licence.gated ? (
            <p className="muted-text">
              {t("licence.screen.gatedNote", {
                defaultValue:
                  "This model is gated: accept the terms on Hugging Face, then download here with your token (Settings > Hugging Face).",
              })}
            </p>
          ) : null}
          {needsAccept ? (
            <div className="button-row">
              <button type="button" className="secondary-button" onClick={onOpenFull}>
                {t("licence.screen.readFull", { defaultValue: "Read the full licence" })}
              </button>
              {licence.gated ? (
                <button type="button" className="secondary-button" onClick={onOpenHub}>
                  {t("licence.screen.openHub", { defaultValue: "Open on Hugging Face" })}
                </button>
              ) : null}
            </div>
          ) : null}
        </div>
        <div className="modal-footer licence-screen__footer">
          {needsTerritory ? (
            <>
              <button type="button" className="secondary-button" onClick={onDismiss}>
                {t("licence.screen.notNow", { defaultValue: "Not now" })}
              </button>
              <button type="button" className="primary-button" disabled={!picked} onClick={() => picked && onAccept(picked)}>
                {t("territoryGate.screen.confirm", { defaultValue: "Confirm" })}
              </button>
            </>
          ) : needsAccept ? (
            <>
              <button type="button" className="secondary-button" onClick={onDismiss}>
                {t("licence.screen.notNow", { defaultValue: "Not now" })}
              </button>
              <button type="button" className="primary-button" onClick={() => onAccept()}>
                {licence.gated
                  ? t("licence.screen.accepted", { defaultValue: "I have accepted" })
                  : t("licence.action.accept", { defaultValue: "Accept licence" })}
              </button>
            </>
          ) : (
            <button type="button" className="primary-button" onClick={onDismiss}>
              {t("licence.screen.ok", { defaultValue: "OK" })}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
