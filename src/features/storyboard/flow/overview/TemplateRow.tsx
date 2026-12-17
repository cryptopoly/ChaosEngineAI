/**
 * "Shot list" on Overview (B1492): the shot list template the writer fills in. Automatic (picked from the brief and the
 * song), None (a free list), Trailer, Dialogue scene or Music video, saved at once as `set_plan` (Undo works). Below,
 * what the one in force gives at this length: how many shots and its parts in order. The template itself lives in the
 * backend (`shot_templates.py`); this row only picks and describes it.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { getStoryboardShotTemplates, type StoryboardShotTemplates } from "../../../../api/storyboardPlan";
import type { StoryboardProject, StoryboardShotTemplateChoice } from "../../../../types";
import { planOf } from "../../planLogic";
import type { UseStoryboardResult } from "../../useStoryboard";
import { beatsText, templateChoices, templateSummary } from "./templateLogic";

export interface TemplateRowProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  /** The template in force once known ("none" for a free list): the card hides its shot count hint for a template. */
  onUsed?: (used: string) => void;
}

export function TemplateRow({ story, project, onUsed }: TemplateRowProps) {
  const { t } = useTranslation("studio");
  const chosen = planOf(project).template ?? "auto";
  const [info, setInfo] = useState<StoryboardShotTemplates | null>(null);

  useEffect(() => {
    let live = true;
    getStoryboardShotTemplates(project.id)
      .then((next) => {
        if (!live) return;
        setInfo(next);
        onUsed?.(next.used);
      })
      .catch(() => live && setInfo(null));
    return () => {
      live = false;
    };
  }, [project.id, project.revision]); // onUsed is the card's setter: not a dependency

  function pick(choice: StoryboardShotTemplateChoice) {
    if (choice !== chosen) void story.op("set_plan", { template: choice });
  }

  const summary = info ? templateSummary(info) : null;
  return (
    <div className="flow-overview__row">
      <span id="flow-overview-template" className="eyebrow">{t("flow.overview.template.title", { defaultValue: "Shot list" })}</span>
      <div className="flow-overview__stack">
        <div className="plan-chips" role="group" aria-labelledby="flow-overview-template">
          {templateChoices(info?.suggested ?? null).map((choice) => (
            <button key={choice.id} type="button" className={`plan-chip${chosen === choice.id ? " is-active" : ""}`}
              aria-pressed={chosen === choice.id} disabled={story.busy} onClick={() => pick(choice.id)}>
              {t(`flow.overview.template.${choice.key}`, { defaultValue: choice.label, name: choice.name ? t(`flow.overview.template.${choice.name}`, { defaultValue: choice.nameLabel }) : "" })}
            </button>
          ))}
        </div>
        {summary ? (
          <p className="muted-text" data-testid="template-summary">
            {summary.kind === "free" && chosen === "auto" && !project.plan?.brief?.trim()
              ? t("flow.overview.template.autoNoBrief", { defaultValue: "Picked from the brief once there is one." })
              : summary.kind === "free"
              ? t("flow.overview.template.free", { defaultValue: "The writer plans the shots freely." })
              : t(`flow.overview.template.summary.${summary.kind}`, {
                defaultValue: summary.label,
                count: summary.count,
                parts: beatsText(summary.beats, (beat, fallback) => t(`flow.overview.template.beat.${beat}`, { defaultValue: fallback })),
              })}
            {summary.kind !== "free" ? (
              <> {t("flow.overview.template.how", { defaultValue: "The writer fills in each shot; the app sets its length and framing." })}</>
            ) : null}
          </p>
        ) : null}
      </div>
    </div>
  );
}
