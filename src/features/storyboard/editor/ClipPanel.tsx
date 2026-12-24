/**
 * The selected clip in the Editor (D0224): where it starts and ends in its file (or, for a picture, how long it
 * stays on screen), split at the playhead, how it comes in from the clip before (cut or crossfade), its own sound,
 * and remove. Number fields save when they lose focus or on Enter, within what is possible; the backend checks every
 * value again.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { ScissorsIcon, TrashIcon } from "../../../components/icons/ActionIcons";
import type { StoryboardShot, StoryboardShotSpan } from "../../../types";
import type { RunOp } from "../useStoryboard";
import { dbToPercent, formatClock, percentToDb, settleNumber, splitPoint, trimRange } from "./editorLogic";

export interface ClipPanelProps {
  shot: StoryboardShot;
  index: number;
  span: StoryboardShotSpan | undefined;
  /** The clip's full length in its file, when measured. */
  sourceSeconds: number | null;
  playheadS: number;
  disabled: boolean;
  op: RunOp;
  onRemoved: () => void;
}

function NumberField({ label, value, min, max, step, disabled, onCommit }: {
  label: string; value: number; min: number; max: number; step: number; disabled: boolean; onCommit: (value: number) => void;
}) {
  const { t } = useTranslation("studio");
  const [text, setText] = useState(String(value));
  const [moved, setMoved] = useState(false);
  useEffect(() => setText(String(value)), [value]);
  const commit = () => {
    const next = settleNumber(text, value, min, max);
    setText(String(next.value));
    if (next.moved) setMoved(true);
    if (next.value !== value) onCommit(next.value);
  };
  return (
    <div className="editor-panel__field">
      <label className="control-stack">
        <span className="eyebrow">{label}</span>
        <input
          type="number"
          className="text-input"
          value={text}
          min={min}
          max={max}
          step={step}
          disabled={disabled}
          onChange={(event) => {
            setText(event.target.value);
            setMoved(false);
          }}
          onBlur={commit}
          onKeyDown={(event) => event.key === "Enter" && commit()}
        />
      </label>
      <p className="muted-text editor-panel__note" role="status">
        {moved ? t("editor.trim.range", { defaultValue: "Possible here: {min, number} to {max, number}.", min, max }) : null}
      </p>
    </div>
  );
}

const round = (value: number) => Math.round(value * 100) / 100;

export function ClipPanel({ shot, index, span, sourceSeconds, playheadS, disabled, op, onRemoved }: ClipPanelProps) {
  const { t } = useTranslation("studio");
  const picture = Boolean(shot.holdStill);
  const at = span ? splitPoint(span, shot, playheadS) : null;
  const end = round(sourceSeconds ?? span?.source_out ?? shot.seconds);
  const { startMax, endMin } = trimRange(shot.trimIn, shot.trimOut, end);
  const fade = shot.transition.type === "crossfade";
  const name = shot.title || t("board.shot.untitled", { defaultValue: "Shot {n}", n: index + 1 });

  return (
    <section className="editor-panel" aria-label={t("editor.clip.label", { defaultValue: "Selected clip" })}>
      <header className="editor-panel__head">
        <h3 title={name}>{name}</h3>
        <span className="muted-text">{formatClock(span?.duration ?? shot.seconds)}</span>
      </header>
      {picture ? (
        <NumberField
          label={t("editor.clip.pictureSeconds", { defaultValue: "Seconds on screen" })}
          value={round(shot.seconds)}
          min={0.5}
          max={60}
          step={0.5}
          disabled={disabled}
          onCommit={(seconds) => void op("edit_shot", { shotId: shot.id, seconds })}
        />
      ) : (
        <div className="editor-panel__row">
          <NumberField
            label={t("editor.clip.start", { defaultValue: "Starts at (s)" })}
            value={round(shot.trimIn)}
            min={0}
            max={startMax}
            step={0.1}
            disabled={disabled}
            onCommit={(trimIn) => void op("edit_shot", { shotId: shot.id, trimIn })}
          />
          <NumberField
            label={t("editor.clip.end", { defaultValue: "Ends at (s)" })}
            value={round(shot.trimOut ?? end)}
            min={endMin}
            max={end}
            step={0.1}
            disabled={disabled}
            onCommit={(trimOut) => void op("edit_shot", { shotId: shot.id, trimOut })}
          />
        </div>
      )}
      <button
        type="button"
        className="secondary-button"
        disabled={disabled || at === null}
        title={at === null ? t("editor.clip.splitHint", { defaultValue: "Move the playhead inside this clip to split it there." }) : undefined}
        onClick={() => at !== null && void op("split_shot", { shotId: shot.id, at })}
      >
        <ScissorsIcon /> {t("editor.clip.split", { defaultValue: "Split at playhead" })}
      </button>
      {index > 0 ? (
        <div className="editor-panel__row">
          <label className="control-stack editor-panel__field">
            <span className="eyebrow">{t("editor.clip.comesIn", { defaultValue: "Comes in with" })}</span>
            <select
              className="text-input"
              value={fade ? "crossfade" : "cut"}
              disabled={disabled}
              onChange={(event) =>
                void op("edit_shot", {
                  shotId: shot.id,
                  transition: event.target.value === "crossfade" ? { type: "crossfade", seconds: shot.transition.seconds || 0.5 } : { type: "cut", seconds: 0 },
                })
              }
            >
              <option value="cut">{t("editor.clip.cut", { defaultValue: "A cut" })}</option>
              <option value="crossfade">{t("editor.clip.crossfade", { defaultValue: "Crossfade" })}</option>
            </select>
          </label>
          {fade ? (
            <NumberField
              label={t("editor.clip.fadeSeconds", { defaultValue: "Crossfade (s)" })}
              value={round(shot.transition.seconds)}
              min={0.1}
              max={5}
              step={0.1}
              disabled={disabled}
              onCommit={(seconds) => void op("edit_shot", { shotId: shot.id, transition: { type: "crossfade", seconds } })}
            />
          ) : null}
        </div>
      ) : null}
      {picture ? null : (
        <label className="control-stack editor-panel__field">
          <span className="eyebrow">
            {t("editor.clip.sound", { defaultValue: "Clip's own sound: {percent}%", percent: dbToPercent(shot.nativeSoundDb) })}
          </span>
          <input
            type="range"
            min={0}
            max={100}
            step={5}
            defaultValue={dbToPercent(shot.nativeSoundDb)}
            key={`${shot.id}:${shot.nativeSoundDb}`}
            disabled={disabled}
            aria-label={t("editor.clip.soundLabel", { defaultValue: "Clip's own sound" })}
            onPointerUp={(event) => void op("edit_shot", { shotId: shot.id, nativeSoundDb: percentToDb(Number(event.currentTarget.value)) })}
            onKeyUp={(event) => void op("edit_shot", { shotId: shot.id, nativeSoundDb: percentToDb(Number(event.currentTarget.value)) })}
          />
        </label>
      )}
      <button
        type="button"
        className="secondary-button danger-text"
        disabled={disabled}
        onClick={() => {
          onRemoved();
          void op("remove_shot", { shotId: shot.id });
        }}
      >
        <TrashIcon /> {t("editor.clip.remove", { defaultValue: "Remove from the film" })}
      </button>
      <p className="muted-text editor-panel__note">
        {t("editor.clip.safe", { defaultValue: "Your own file is never changed. Undo brings a removed clip back." })}
      </p>
    </section>
  );
}
