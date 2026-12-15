/**
 * The Timeline step's "Picture and sound together" card: whether the clips keep their own sound (every shot at once
 * through `edit_shot`; a shot's own level stays in the inspector), and the end title after the last shot (the
 * export's end card: on or off, its words and how long it shows).
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardProject } from "../../../../types";
import { clipSoundState } from "../../mixer/clipSound";
import { endTitleText } from "./timelineLogic";

export interface PictureSoundCardProps {
  project: StoryboardProject;
  disabled: boolean;
  onClipSound: (on: boolean) => void;
  onEndTitle: (change: { endCard?: boolean; endText?: string; cardSeconds?: number }) => void;
}

const CARD_SECONDS = [1, 2, 3, 4, 5];

export function PictureSoundCard({ project, disabled, onClipSound, onEndTitle }: PictureSoundCardProps) {
  const { t } = useTranslation("studio");
  const state = clipSoundState(project.shots);
  const on = Boolean(project.export.endCard);
  const saved = project.export.endText ?? "";
  const [text, setText] = useState(saved);
  useEffect(() => setText(saved), [saved]);
  const seconds = project.export.cardSeconds ?? 2;

  return (
    <section className="flow-timeline__card" aria-labelledby="flow-together-title">
      <h3 id="flow-together-title">{t("flow.timeline.together.title", { defaultValue: "Picture and sound together" })}</h3>
      <p className="muted-text">
        {t("flow.timeline.together.body", { defaultValue: "Every lane in one place: the clips in their order, the music under them, voice lines, effects and the title. Drag a sound to move it, or its edges to trim it." })}
      </p>
      <label className="check-row">
        <input
          type="checkbox"
          checked={state !== "muted"}
          ref={(el) => {
            if (el) el.indeterminate = state === "mixed";
          }}
          disabled={disabled || project.shots.length === 0}
          onChange={(event) => onClipSound(event.target.checked)}
        />
        {t("flow.timeline.together.clipSound", { defaultValue: "The clips keep their own sound" })}
      </label>
      {state === "mixed" ? (
        <p className="muted-text">{t("flow.timeline.together.clipSoundMixed", { defaultValue: "Some shots play their own sound and some do not. Each shot's level is in its inspector." })}</p>
      ) : null}
      <label className="check-row">
        <input type="checkbox" checked={on} disabled={disabled} onChange={(event) => onEndTitle({ endCard: event.target.checked })} />
        {t("flow.timeline.together.endTitle", { defaultValue: "Show the title at the end" })}
      </label>
      {on ? (
        <div className="flow-timeline__actions">
          <label className="flow-timeline__field flow-timeline__grow">
            <span className="eyebrow">{t("flow.timeline.together.endText", { defaultValue: "Title" })}</span>
            <input
              type="text"
              className="text-input"
              maxLength={200}
              value={text}
              placeholder={endTitleText({ name: project.name, export: { ...project.export, endText: "" } })}
              disabled={disabled}
              onChange={(event) => setText(event.target.value)}
              onBlur={() => {
                if (text.trim() !== saved.trim()) onEndTitle({ endText: text.trim() });
              }}
              onKeyDown={(event) => {
                if (event.key === "Enter") event.currentTarget.blur();
              }}
            />
          </label>
          <label className="flow-timeline__count">
            <span className="eyebrow">{t("flow.timeline.together.seconds", { defaultValue: "Seconds" })}</span>
            <select className="text-input" value={seconds} disabled={disabled} onChange={(event) => onEndTitle({ cardSeconds: Number(event.target.value) })}>
              {CARD_SECONDS.map((n) => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </label>
        </div>
      ) : null}
      {on ? (
        <p className="muted-text">
          {t("flow.timeline.together.endTitleNote", { defaultValue: "Shown for {seconds} s after the last shot, in the exported film and in the full-film player. The music plays on under it and fades out." , seconds })}
        </p>
      ) : null}
    </section>
  );
}
