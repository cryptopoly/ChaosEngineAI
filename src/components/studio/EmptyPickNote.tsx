/**
 * Why a Studio recommends no model on this computer: what the least demanding one takes beside what a model can use here,
 * and a smaller one whose engine cannot be used here (`emptyPick`). Renders nothing when one is recommended.
 */
import { useTranslation } from "react-i18next";
import type { AdviceJob, EngineMissing, ModelAdvicePick } from "../../types";
import type { ModelFit } from "../../types/models";
import { emptyPick, onlyJustFits } from "../../utils/openingModel";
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
  /** What the chosen model lacks: the notice beside this one says it, so the same engine is not named here again. */
  said?: EngineMissing | null;
  /** Only the sentences, inside a card of the screen's own. */
  plain?: boolean;
  /** Opens the Models page; without it there is no button (the screen has its own). */
  onOpenModels?: () => void;
}

export function EmptyPickNote({ kind, rows, jobs, said, plain, onOpenModels }: EmptyPickNoteProps) {
  const { t } = useTranslation("studio");
  const empty = emptyPick(rows, jobs);
  if (!empty) return null;
  const { blocked, least } = empty;
  const gb = (value: number) => formatGb(t as unknown as (key: string, options: Record<string, unknown>) => string, value);
  const onlyJust = least && onlyJustFits(least.fit);
  const text = (
    <p data-testid={plain ? "empty-pick" : undefined}>
      {onlyJust
        ? t("picturePages.onlyJust", {
            model: least.name, size: gb(least.fit!.needGb!), usable: gb(least.fit!.usableGb),
            defaultValue: "{model} runs here with little memory to spare: it needs about {size} of the {usable} a model can use on this computer. Close large apps first.",
          })
        : kind === "image"
          ? t("emptyPick.pictures", { defaultValue: "No picture model here fits this computer well." })
          : t("emptyPick.clips", { defaultValue: "No clip model here fits this computer well." })}{" "}
      {least && !onlyJust
        ? t("emptyPick.least", {
            model: least.name, size: gb(least.fit!.needGb!), usable: gb(least.fit!.usableGb),
            defaultValue: "{model} asks for the least memory of those you can use here: about {size}, and a model can use about {usable} on this computer.",
          })
        : null}
      {blocked?.engineMissing && blocked.engineMissing.engine !== said?.engine
        ? ` ${t("emptyPick.engine", {
            model: blocked.name, size: gb(blocked.fit!.needGb!), reason: engineMissingText(blocked.engineMissing),
            defaultValue: "{model} takes less, about {size}. {reason}",
          })}`
        : null}
    </p>
  );
  if (plain) return text;
  return (
    <div className="callout warning" data-testid="empty-pick">
      {text}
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
