/**
 * The label on a shot whose clip in use the picture check found wrong (D0234): the chat model that sees pictures
 * looked at eight frames of it and named a fault. Advice only (the check can be wrong), with "Remake clip": a new clip
 * from the same picture. The lead's Keep going run remakes such a clip once by itself.
 */
import { useTranslation } from "react-i18next";
import type { StoryboardShot } from "../../../../types";
import { WarnIcon } from "../shots/ShotsIcons";
import "../shots/shots.css";

export interface ClipLookNoteProps {
  shot: StoryboardShot;
  disabled: boolean;
  onRemake: () => void;
}

export function ClipLookNote({ shot, disabled, onRemake }: ClipLookNoteProps) {
  const { t } = useTranslation("studio");
  const look = shot.takes.find((x) => x.id === shot.activeTake)?.look;
  if (!look || look.ok) return null;
  const fault = look.fault.trim();
  return (
    <div className="flow-checks__note" role="note" data-testid={`clip-look-${shot.id}`}>
      <WarnIcon />
      <p>
        {fault
          ? t("flow.clipLook.fault", { defaultValue: "The picture check thinks this clip has a fault: {fault}. It can be wrong, so look before you remake it.", fault })
          : t("flow.clipLook.noReason", { defaultValue: "The picture check thinks this clip has a fault. It can be wrong, so look before you remake it." })}
      </p>
      <button type="button" className="secondary-button small-button" disabled={disabled} onClick={onRemake}>
        {t("flow.clipLook.remake", { defaultValue: "Remake clip" })}
      </button>
    </div>
  );
}
