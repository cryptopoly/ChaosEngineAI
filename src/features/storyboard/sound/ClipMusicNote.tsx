/**
 * The note on a shot whose clip had music in its own sound (B1491, D0236: no music in clips): muted in the film, with
 * "Keep its sound" (the `edit_shot` op's `keepClipMusic`); once kept, "Mute it again".
 */
import { useTranslation } from "react-i18next";
import type { StoryboardShot } from "../../../types";
import { WarnIcon } from "../flow/shots/ShotsIcons";
import { clipMusic } from "./soundLogic";
import "../flow/shots/shots.css";

export interface ClipMusicNoteProps {
  shot: StoryboardShot;
  disabled: boolean;
  onKeep: (keep: boolean) => void;
}

export function ClipMusicNote({ shot, disabled, onKeep }: ClipMusicNoteProps) {
  const { t } = useTranslation("studio");
  const state = clipMusic(shot);
  if (!state) return null;
  return (
    // A warning on the clip itself, in the shot checks' style (polish review n9), not a full-width neutral box.
    <div className="flow-checks__note flow-clip-music" role="note" data-testid={`clip-music-${shot.id}`}>
      <WarnIcon />
      <p>
        {state === "muted"
          ? t("flow.sound.clipMuted", { defaultValue: "Music was found in this clip's sound, so its sound is muted in the film." })
          : t("flow.sound.clipKept", { defaultValue: "Music was found in this clip's sound. You chose to keep it." })}
      </p>
      <button type="button" className="secondary-button small-button" disabled={disabled} onClick={() => onKeep(state === "muted")}>
        {state === "muted"
          ? t("flow.sound.keep", { defaultValue: "Keep its sound" })
          : t("flow.sound.muteAgain", { defaultValue: "Mute it again" })}
      </button>
    </div>
  );
}
