/**
 * "Variations for every shot…": pictures or clips, 1, 2 or 4 for each shot, the total time, Start. One run for all
 * of them. It covers the shots asked for (every shot when none), leaving out locked shots and shots the action does
 * not work on; each variation is made at the size of the take it varies. A modal dialog, a sheet on a narrow screen.
 */
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { CloseIcon } from "../../../components/icons/ActionIcons";
import { useDialogFocus } from "../../../hooks/useDialogFocus";
import type { StoryboardProject, VariationCount } from "../../../types";
import { useLeadHold } from "../lead/LeadHold";
import type { TFn } from "../qualityText";
import type { UseStoryboardResult } from "../useStoryboard";
import { MorePopover } from "./MorePopover";
import { useVariationEstimate } from "./useVariationEstimate";
import { defaultCount, startArgs, takeLimitText, variationRequest, variationShotIds, type VariationAction } from "./variationsLogic";
import "./variations.css";

export interface MoreVariationsDialogProps {
  project: StoryboardProject;
  /** The shots to vary (several at once); every unlocked shot the action works on when empty. */
  shotIds: string[];
  story: Pick<UseStoryboardResult, "startBatch" | "batch" | "busy">;
  onClose: () => void;
  /** Open on this action; pictures when left out. */
  action?: VariationAction;
}

export function MoreVariationsDialog({ project, shotIds, story, onClose, action: initial = "more-stills" }: MoreVariationsDialogProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const hold = useLeadHold();
  const dialog = useRef<HTMLDivElement>(null);
  useDialogFocus(dialog, { onEscape: onClose });
  const [action, setAction] = useState<VariationAction>(initial);
  const [count, setCount] = useState<VariationCount>(defaultCount(initial));
  const [starting, setStarting] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const asked = shotIds.length > 0 ? project.shots.filter((shot) => shotIds.includes(shot.id)) : project.shots;
  const eligible = variationShotIds(project.shots, action, shotIds);
  const request = eligible.length > 0 ? variationRequest(action, eligible, count, null) : null;
  const { estimate, loading } = useVariationEstimate(project.id, project.revision, request);
  const over = project.shots
    .map((shot, index) => ({ shot, number: index + 1 }))
    .filter(({ shot }) => eligible.includes(shot.id))
    .map(({ shot, number }) => takeLimitText(tf, number, shot.takes.length, count))
    .find((text) => text !== null);
  const blocked =
    hold ??
    (eligible.length === 0
      ? action === "more-stills"
        ? t("variations.many.nonePictures", { defaultValue: "No shot here can make more pictures. Locked shots, uploads and shots that do not start from a picture are left out." })
        : t("variations.many.noneClips", { defaultValue: "No shot here can make more clips yet. A shot needs a picture first, and locked shots and uploads are left out." })
      : null) ??
    over ??
    null;

  function choose(next: VariationAction) {
    setAction(next);
    setCount(defaultCount(next));
    setFailed(null);
  }

  async function start() {
    if (!request || blocked) return;
    setStarting(true);
    setFailed(null);
    const ok = await story.startBatch(...startArgs(request));
    setStarting(false);
    if (ok) onClose();
    else setFailed(t("variations.notStarted", { defaultValue: "It did not start. Try again in a moment." }));
  }

  const title =
    shotIds.length > 0
      ? t("variations.many.titleSome", { defaultValue: "Variations for {n, plural, one {# shot} other {# shots}}", n: asked.length })
      : t("variations.many.title", { defaultValue: "Variations for every shot" });

  return (
    <div className="modal-overlay picker-overlay variations-overlay" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <div ref={dialog} className="modal-content variations variations--many" role="dialog" aria-modal="true" aria-labelledby="variations-many-title">
        <div className="variations__head">
          <div className="variations__heading">
            <h3 id="variations-many-title">{title}</h3>
            <p className="muted-text">
              {t("variations.many.covers", {
                defaultValue: "{n} of {total, plural, one {# shot} other {# shots}}. Locked shots and shots this does not work on are left out.",
                n: eligible.length,
                total: asked.length,
              })}
            </p>
          </div>
          <button
            type="button"
            className="secondary-button icon-button"
            aria-label={t("storyboard.close", { defaultValue: "Close" })}
            title={t("storyboard.close", { defaultValue: "Close" })}
            onClick={onClose}
          >
            <CloseIcon />
          </button>
        </div>
        <MorePopover
          idBase="variations-many"
          action={action}
          title={null}
          count={count}
          onCount={setCount}
          draft={null}
          total={count * eligible.length}
          estimate={estimate}
          loading={loading && eligible.length > 0}
          blocked={blocked}
          starting={starting || story.busy}
          failed={failed}
          onStart={() => void start()}
          onCancel={onClose}
        >
          <fieldset className="variations-popover__field">
            <legend className="preset-row-label">{t("variations.many.what", { defaultValue: "Make more" })}</legend>
            <label className="check-row">
              <input type="radio" name="variations-many-what" checked={action === "more-stills"} onChange={() => choose("more-stills")} />
              {t("variations.many.pictures", { defaultValue: "Pictures" })}
            </label>
            <label className="check-row">
              <input type="radio" name="variations-many-what" checked={action === "more-clips"} onChange={() => choose("more-clips")} />
              {t("variations.many.clips", { defaultValue: "Clips, from the picture each shot uses" })}
            </label>
          </fieldset>
        </MorePopover>
      </div>
    </div>
  );
}
