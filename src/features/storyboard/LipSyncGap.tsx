/**
 * Shots with a vocal that the film's clips model cannot follow (backend `automatic.lip_sync_gap`, on the ready check's
 * clips line): what is wrong, the model that can, with its size, and the two ways on: that model, or the film without
 * lip sync. Said before anything is made: in Do the rest, on Clips and in the lip-sync table. The shell provides it.
 */
import i18next from "i18next";
import { createContext, useContext } from "react";
import { useTranslation } from "react-i18next";
import { formatGb } from "../../components/RunEstimateStrip";
import { adviceBeforeText, adviceLicenceText } from "../../components/studio/adviceText";
import type { LipSyncGap, StoryboardShot } from "../../types";
import { hasClipInFilm } from "./flow/pictures/makingLogic";
import type { ProjectAppTab } from "./ProjectShell";
import type { UseStoryboardResult } from "./useStoryboard";

type TFn = (key: string, options: Record<string, unknown>) => string;

export interface LipSyncGapDeps {
  gap: LipSyncGap;
  op: UseStoryboardResult["op"];
  onOpenAppTab?: (tab: ProjectAppTab, search?: string) => void;
}

export const LipSyncGapContext = createContext<LipSyncGapDeps | null>(null);

/** What the gap goes by, as the backend reads it (`automatic.lip_sync_gap`, `has_vocal`): the shots with a vocal, and
 * which of them still wait for a clip that follows it. The ready check is read again when it changes. */
export function vocalsKey(shots: readonly StoryboardShot[]): string {
  return shots.filter((shot) => shot.vocalClip && shot.startFrom !== "upload")
    .map((shot) => `${shot.id}${!shot.locked && (shot.status !== "done" || !hasClipInFilm(shot)) ? "?" : ""}`).join(",");
}

/** For the helpers that take a page's own `t`. */
const say: TFn = (key, options) => i18next.t(`studio:${key}`, options);

/** What is wrong and which model can do it, in one text (a refused start says the same). */
export function lipSyncGapText({ shotIds, model, pick }: LipSyncGap): string {
  const wrong = model
    ? i18next.t("studio:lipSyncModel.cannot", { n: shotIds.length, model, defaultValue: "{n, plural, one {# shot has} other {# shots have}} a vocal to lip-sync, and {model} cannot do that." })
    : i18next.t("studio:lipSyncModel.none", { n: shotIds.length, defaultValue: "{n, plural, one {# shot has} other {# shots have}} a vocal to lip-sync, and no clip model that can do that is ready." });
  if (!pick) return `${wrong} ${i18next.t("studio:lipSyncModel.nobody", { defaultValue: "None that can runs on this computer. Without their vocals, these shots are made as ordinary clips." })}`;
  const can = pick.installed
    ? i18next.t("studio:lipSyncModel.use", { model: pick.name, defaultValue: "{model} can. It then makes every clip of this film." })
    : pick.sizeGb
      ? i18next.t("studio:lipSyncModel.get", { model: pick.name, size: formatGb(say, pick.sizeGb), defaultValue: "{model} can, after a download of {size}. It then makes every clip of this film." })
      : i18next.t("studio:lipSyncModel.getPlain", { model: pick.name, defaultValue: "{model} can, once it is downloaded. It then makes every clip of this film." });
  return [wrong, can, adviceBeforeText(say, pick), pick.installed ? null : adviceLicenceText(say, pick)].filter(Boolean).join(" ");
}

/** The ways on: the model that can (used, its engine installed, or got), and the film without lip sync. */
export function LipSyncGapHelp() {
  const { t } = useTranslation("studio");
  const deps = useContext(LipSyncGapContext);
  if (!deps) return null;
  const { gap: { pick, shotIds }, op, onOpenAppTab } = deps;
  let model: { label: string; onClick: () => void } | null = null;
  if (pick?.installed && !pick.engineMissing) {
    model = { label: t("advice.switchTo", { model: pick.name, defaultValue: "Switch to {model}" }), onClick: () => void op("edit_project", { defaults: { videoModel: pick.id } }) };
  } else if (pick && onOpenAppTab) {
    model = pick.installed
      ? { label: t("waitingModel.videoStudio", { defaultValue: "Open Video Studio" }), onClick: () => onOpenAppTab("video-studio", pick.id) }
      : { label: t("advice.get", { model: pick.name, defaultValue: "Get {model}" }), onClick: () => onOpenAppTab("video-models", pick.name) };
  }
  return (
    <span className="button-row">
      {model ? <button type="button" className="secondary-button" onClick={model.onClick}>{model.label}</button> : null}
      <button type="button" className="secondary-button" onClick={() => void op("clear_vocals", { shotIds })}
        title={t("lipSyncModel.withoutHint", { defaultValue: "Takes the vocals off these shots, so they are made as ordinary clips. Undo brings them back." })}>
        {t("lipSyncModel.without", { defaultValue: "Film without lip sync" })}
      </button>
    </span>
  );
}

/** Both, as a note on a step. ``id``: what a Make button that is off for it points at. */
export function LipSyncGapNote({ id }: { id?: string }) {
  const deps = useContext(LipSyncGapContext);
  if (!deps) return null;
  return (
    <div className="callout warning" role="note" data-testid="lip-sync-gap">
      <span id={id}>{lipSyncGapText(deps.gap)}</span>
      <LipSyncGapHelp />
    </div>
  );
}
