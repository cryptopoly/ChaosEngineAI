/**
 * The title and end cards on the film (S15), in the Export tab: a title card at the start and an end card at the
 * end, with their text and length. The background comes from the style references; the small card here shows it.
 * "Play film" and the export both draw what is set here. A closed group under the export settings (D0178), its
 * summary naming what is on.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Disclosure } from "../../components/Disclosure";
import { summaryLine } from "../../components/studioSummary";
import type { StoryboardProject } from "../../types";
import { cardLook, cardText } from "./preview/brandCards";
import { fontStack } from "./preview/RoughCutStage";
import type { SaveResult } from "./unsavedText";
import { useUnsavedText } from "./useUnsavedText";
import "./preview/brand.css";

export const CARD_SECONDS = [1, 1.5, 2, 3, 4, 5];

export interface BrandCardsPanelProps {
  project: StoryboardProject;
  disabled: boolean;
  onChange: (change: Partial<StoryboardProject["export"]>) => SaveResult;
}

function CardTextField({ id, value, placeholder, label, disabled, onSave }: {
  id: string;
  value: string;
  placeholder: string;
  label: string;
  disabled: boolean;
  onSave: (text: string) => SaveResult;
}) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  const unsaved = useUnsavedText(`cards:${id}`, {
    text: draft,
    saved: value,
    dirty: draft.replace(/\s+/g, " ").trim() !== value,
    send: onSave,
    restore: setDraft,
  });
  return (
    <>
      <input
        type="text"
        className="text-input brand-cards__text"
        value={draft}
        placeholder={placeholder}
        maxLength={200}
        aria-label={label}
        disabled={disabled}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={() => {
          const next = draft.replace(/\s+/g, " ").trim();
          if (next !== value) unsaved.save(next);
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter") (event.target as HTMLInputElement).blur();
        }}
      />
      {unsaved.notice}
    </>
  );
}

export function BrandCardsPanel({ project, disabled, onChange }: BrandCardsPanelProps) {
  const { t } = useTranslation("studio");
  const settings = project.export;
  const look = cardLook(project);
  const seconds = settings.cardSeconds ?? 2;
  const anyCard = Boolean(settings.titleCard || settings.endCard);
  const summary = summaryLine(
    [
      settings.titleCard ? t("board.brandFilm.summaryTitle", { defaultValue: "Title card" }) : null,
      settings.endCard ? t("board.brandFilm.summaryEnd", { defaultValue: "End card" }) : null,
    ],
    t("board.brandFilm.summaryNone", { defaultValue: "Nothing added" }),
  );
  return (
    <Disclosure id="export-brand" title={t("board.brandFilm.cardsTitle", { defaultValue: "Title and end cards" })} summary={summary}>
      <section className="brand-cards" aria-label={t("board.brandFilm.cardsTitle", { defaultValue: "Title and end cards" })}>
        <fieldset className="brand-cards__options" disabled={disabled}>
          <legend className="sr-only">{t("board.brandFilm.cardsTitle", { defaultValue: "Title and end cards" })}</legend>
          <div className="brand-cards__card-row">
            <label className="check-row">
              <input type="checkbox" checked={Boolean(settings.titleCard)} onChange={(event) => onChange({ titleCard: event.target.checked })} />{" "}
              {t("board.brandFilm.titleCard", { defaultValue: "Title card at the start" })}
            </label>
            <CardTextField
              id="title"
              value={settings.titleText ?? ""}
              placeholder={project.name}
              label={t("board.brandFilm.titleText", { defaultValue: "Title card text (empty: the project name)" })}
              disabled={disabled || !settings.titleCard}
              onSave={(text) => onChange({ titleText: text })}
            />
          </div>
          <div className="brand-cards__card-row">
            <label className="check-row">
              <input type="checkbox" checked={Boolean(settings.endCard)} onChange={(event) => onChange({ endCard: event.target.checked })} />{" "}
              {t("board.brandFilm.endCard", { defaultValue: "End card at the end" })}
            </label>
            <CardTextField
              id="end"
              value={settings.endText ?? ""}
              placeholder={project.name}
              label={t("board.brandFilm.endText", { defaultValue: "End card text (empty: the project name)" })}
              disabled={disabled || !settings.endCard}
              onSave={(text) => onChange({ endText: text })}
            />
          </div>
          <label className="brand-cards__seconds">
            {t("board.brandFilm.seconds", { defaultValue: "Each card lasts" })}{" "}
            <select
              className="text-input brand-cards__select"
              value={String(seconds)}
              disabled={disabled || !anyCard}
              onChange={(event) => onChange({ cardSeconds: Number(event.target.value) })}
            >
              {CARD_SECONDS.map((value) => (
                <option key={value} value={String(value)}>
                  {t("board.brandFilm.secondsValue", { defaultValue: "{seconds} s", seconds: value })}
                </option>
              ))}
            </select>
          </label>
        </fieldset>
        {anyCard ? (
          <div className="brand-cards__sample" aria-hidden="true">
            <span
              className="brand-cards__swatch"
              style={{ background: look.background, color: look.colour, fontFamily: fontStack(look.font) }}
            >
              {cardText(project, settings.titleCard ? "title" : "end")}
            </span>
            <span className="muted-text">
              {t("board.brandFilm.lookNoteStyle", {
                defaultValue: "The background comes from the style pictures. Play film shows the cards too.",
              })}
            </span>
          </div>
        ) : null}
      </section>
    </Disclosure>
  );
}
