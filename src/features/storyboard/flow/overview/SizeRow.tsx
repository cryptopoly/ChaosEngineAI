/**
 * The film's size on Overview (the one place it is chosen in a project): 720p, 1080p and 4K, each with the fit word the
 * lead's ready check worked out for this computer and the film's clips model (`ready.resolutions`), and one more chip
 * only while the film uses another size.
 */
import { useTranslation } from "react-i18next";
import type { LeadReady } from "../../../../api/storyboardLead";
import type { StoryboardProject } from "../../../../types";
import { sizeName } from "../../lead/leadPauseText";
import { MAIN_SIZES, MORE_SIZES } from "../../lead/leadReady";

export interface SizeRowProps {
  project: StoryboardProject;
  ready: LeadReady | null;
  busy: boolean;
  labelId: string;
  onUseSize: (resolution: string) => void;
}

export function SizeRow({ project, ready, busy, labelId, onUseSize }: SizeRowProps) {
  const { t } = useTranslation("studio");
  const d = project.defaults;
  const sizes: string[] = [...MAIN_SIZES, ...MORE_SIZES.filter((key) => key === d.resolution)];
  return (
    <div className="flow-overview__stack">
      <div className="preset-row" role="radiogroup" aria-labelledby={labelId}>
        {sizes.map((key) => {
          const level = ready?.resolutions[key]?.level;
          const fitWord = level === "safe"
            ? t("storyProjects.format.fit.safe", { defaultValue: "Fits" })
            : level === "tight"
              ? t("storyProjects.format.fit.tight", { defaultValue: "Tight" })
              : level === "wontfit"
                ? t("storyProjects.format.fit.wontfit", { defaultValue: "Will not fit" })
                : null;
          const on = d.resolution === key;
          return (
            <button key={key} type="button" role="radio" aria-checked={on} disabled={busy}
              className={`preset-pill${on ? " active" : ""}`} data-fit={level ?? "unknown"}
              onClick={() => !on && onUseSize(key)}>
              <span className="preset-pill-label">{sizeName(key)}</span>
              {fitWord ? <span className="preset-pill-sub">{fitWord}</span> : null}
            </button>
          );
        })}
      </div>
      <span className="muted-text">
        {t("flow.overview.film.sizeNote", {
          defaultValue: "What this computer can make with the clips model. {width} × {height}.",
          width: d.width,
          height: d.height,
        })}
      </span>
    </div>
  );
}
