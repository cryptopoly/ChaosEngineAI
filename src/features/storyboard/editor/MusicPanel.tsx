/**
 * The Editor's music (D0224): each song or sound file on the music lane with its volume, fade in, fade out (the
 * fade out also lands at the film's end when the music runs past it), repeat to fill the film, and remove. New
 * music comes in through Add files; the Mixer tab has the full lane editor.
 */
import { useTranslation } from "react-i18next";
import { TrashIcon } from "../../../components/icons/ActionIcons";
import type { StoryboardProject } from "../../../types";
import type { RunOp } from "../useStoryboard";
import { dbToPercent, formatClock, musicClips, percentToDb } from "./editorLogic";

export interface MusicPanelProps {
  project: StoryboardProject;
  disabled: boolean;
  op: RunOp;
}

const FADES = [0, 0.5, 1, 2, 3, 5];

export function MusicPanel({ project, disabled, op }: MusicPanelProps) {
  const { t } = useTranslation("studio");
  const clips = musicClips(project);
  if (!clips.length) {
    return (
      <p className="muted-text editor-music__empty">
        {t("editor.music.none", { defaultValue: "No music yet. Add an MP3, WAV, M4A or other sound file with Add files." })}
      </p>
    );
  }
  return (
    <ul className="editor-music" aria-label={t("editor.music.label", { defaultValue: "Music" })}>
      {clips.map((clip) => {
        const name = clip.source.label || clip.source.path.split("/").pop() || clip.id;
        const fadeSelect = (field: "fadeIn" | "fadeOut", label: string) => (
          <label className="control-stack editor-panel__field">
            <span className="eyebrow">{label}</span>
            <select
              className="text-input"
              value={clip[field]}
              disabled={disabled}
              onChange={(event) => {
                const seconds = Number(event.target.value);
                void op("edit_audio", field === "fadeIn" ? { clipId: clip.id, fadeIn: seconds } : { clipId: clip.id, fadeOut: seconds });
              }}
            >
              {[...new Set([...FADES, clip[field]])].sort((a, b) => a - b).map((value) => (
                <option key={value} value={value}>
                  {value === 0 ? t("editor.music.noFade", { defaultValue: "None" }) : t("editor.music.seconds", { defaultValue: "{n} s", n: value })}
                </option>
              ))}
            </select>
          </label>
        );
        return (
          <li key={clip.id} className="editor-music__item">
            <div className="editor-music__head">
              <strong title={name}>{name}</strong>
              <span className="muted-text">
                {clip.source.measuredSeconds ? formatClock(clip.source.measuredSeconds) : ""}
              </span>
            </div>
            <label className="control-stack editor-panel__field editor-music__volume">
              <span className="eyebrow">{t("editor.music.volume", { defaultValue: "Volume: {percent}%", percent: dbToPercent(clip.gainDb) })}</span>
              <input
                type="range"
                min={0}
                max={100}
                step={5}
                defaultValue={dbToPercent(clip.gainDb)}
                key={`${clip.id}:${clip.gainDb}`}
                disabled={disabled}
                aria-label={t("editor.music.volumeLabel", { defaultValue: "Music volume" })}
                onPointerUp={(event) => void op("edit_audio", { clipId: clip.id, gainDb: percentToDb(Number(event.currentTarget.value)) })}
                onKeyUp={(event) => void op("edit_audio", { clipId: clip.id, gainDb: percentToDb(Number(event.currentTarget.value)) })}
              />
            </label>
            {fadeSelect("fadeIn", t("editor.music.fadeIn", { defaultValue: "Fade in" }))}
            {fadeSelect("fadeOut", t("editor.music.fadeOut", { defaultValue: "Fade out" }))}
            <label className="editor-music__check">
              <input
                type="checkbox"
                checked={clip.loop}
                disabled={disabled}
                onChange={(event) => void op("edit_audio", { clipId: clip.id, loop: event.target.checked })}
              />
              {t("editor.music.loop", { defaultValue: "Repeat to fill the film" })}
            </label>
            <button
              type="button"
              className="icon-button"
              disabled={disabled}
              aria-label={t("editor.music.remove", { defaultValue: "Remove {name}", name })}
              onClick={() => void op("remove_audio", { clipId: clip.id })}
            >
              <TrashIcon />
            </button>
          </li>
        );
      })}
    </ul>
  );
}
