/**
 * Why a Studio recommends no model on this computer, and what would help: an engine the app cannot install here, else the
 * model that needs the least memory (`emptyPick`). Renders nothing when one is recommended.
 */
import { useTranslation } from "react-i18next";
import type { AdviceJob, EngineMissing, ModelAdvicePick } from "../../types";
import type { ModelFit } from "../../types/models";
import { emptyPick } from "../../utils/openingModel";
import { formatGb } from "../RunEstimateStrip";
import { engineMissingText } from "./engineText";

interface Row {
  id: string;
  name: string;
  advice?: ModelAdvicePick[];
  fit?: ModelFit | null;
  engineMissing?: EngineMissing | null;
}

export interface EmptyPickNoteProps {
  kind: "image" | "video";
  rows: readonly Row[];
  jobs: readonly AdviceJob[];
  /** Opens the Models page; without it there is no button (the screen has its own). */
  onOpenModels?: () => void;
}

export function EmptyPickNote({ kind, rows, jobs, onOpenModels }: EmptyPickNoteProps) {
  const { t } = useTranslation("studio");
  const empty = emptyPick(rows, jobs);
  if (!empty) return null;
  const { blocked, least } = empty;
  return (
    <div className="callout warning" data-testid="empty-pick">
      <p>
        {kind === "image"
          ? t("emptyPick.pictures", { defaultValue: "No picture model here fits this computer well." })
          : t("emptyPick.clips", { defaultValue: "No clip model here fits this computer well." })}{" "}
        {blocked?.engineMissing
          ? t("emptyPick.engine", { model: blocked.name, reason: engineMissingText(blocked.engineMissing), defaultValue: "{model} would fit. {reason}" })
          : least
            ? t("emptyPick.least", {
                model: least.name,
                size: formatGb(t as unknown as (key: string, options: Record<string, unknown>) => string, least.fit!.needGb!),
                defaultValue: "{model} needs the least memory, about {size}: it may run at a small size, or not at all.",
              })
            : null}
      </p>
      {onOpenModels ? (
        <button type="button" className="secondary-button" onClick={onOpenModels}>
          {kind === "image"
            ? t("board.failure.actionImageModels", { defaultValue: "Open Image Models" })
            : t("board.failure.actionVideoModels", { defaultValue: "Open Video Models" })}
        </button>
      ) : null}
    </div>
  );
}
