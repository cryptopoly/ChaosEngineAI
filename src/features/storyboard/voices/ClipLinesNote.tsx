/**
 * The note on a shot whose clip was heard not to say its lines (D0260), even after the one remake: what was heard,
 * with "Speak it with a voice instead" (the `line_voice` op: the lines go to a voice, spoken on Timeline or by Do the
 * rest) and "Remake clip" (a new clip from the same picture, asked for the same lines).
 */
import { useTranslation } from "react-i18next";
import type { StoryboardShot } from "../../../types";
import { WarnIcon } from "../flow/shots/ShotsIcons";
import { linesUnheard } from "./voicesLogic";
import "../flow/shots/shots.css";

export interface ClipLinesNoteProps {
  shot: StoryboardShot;
  disabled: boolean;
  onVoice: (lineIds: string[]) => void;
  onRemake: () => void;
}

export function ClipLinesNote({ shot, disabled, onVoice, onRemake }: ClipLinesNoteProps) {
  const { t } = useTranslation("studio");
  const lines = linesUnheard(shot);
  if (!lines.length) return null;
  const take = shot.takes.find((x) => x.id === shot.activeTake);
  const heard = take?.speech?.heard.trim() ?? "";
  return (
    <div className="flow-checks__note flow-clip-lines" role="note" data-testid={`clip-lines-${shot.id}`}>
      <WarnIcon />
      <p>
        {heard
          ? t("flow.clipLines.unheard", { defaultValue: "This clip may not say its {n, plural, one {line} other {lines}}. It was heard as: \"{heard}\"", n: lines.length, heard })
          : t("flow.clipLines.silent", { defaultValue: "No speech was heard in this clip, so it may not say its {n, plural, one {line} other {lines}}.", n: lines.length })}
      </p>
      <button type="button" className="secondary-button small-button" disabled={disabled} onClick={() => onVoice(lines.map((l) => l.id))}>
        {t("flow.clipLines.voice", { defaultValue: "Speak it with a voice instead" })}
      </button>
      <button type="button" className="secondary-button small-button" disabled={disabled} onClick={onRemake}>
        {t("flow.clipLines.remake", { defaultValue: "Remake clip" })}
      </button>
    </div>
  );
}
