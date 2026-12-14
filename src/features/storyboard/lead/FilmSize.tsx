/**
 * The film's size, the one place it is chosen in a project (D0230): 720p, 1080p and 4K with what fits this computer,
 * and one more chip only while the film uses another size. Shape, frame rate and models are in Film setup.
 */
import { useTranslation } from "react-i18next";
import type { LeadReady } from "../../../api/storyboardLead";
import type { StoryboardProject } from "../../../types";
import { RESOLUTION_ALIAS } from "../formatLogic";
import { MAIN_SIZES, MORE_SIZES } from "./leadReady";

export const sizeName = (key: string) => RESOLUTION_ALIAS[key as keyof typeof RESOLUTION_ALIAS] ?? key;

export interface FilmSizeProps {
  project: StoryboardProject;
  ready: LeadReady | null;
  busy: boolean;
  onUseSize: (resolution: string) => void;
}

export function FilmSize({ project, ready, busy, onUseSize }: FilmSizeProps) {
  const { t } = useTranslation("studio");
  const sizes: string[] = [...MAIN_SIZES, ...MORE_SIZES.filter((key) => key === project.defaults.resolution)];
  return (
    <section className="film-size" aria-labelledby="lead-size-title">
      <h4 id="lead-size-title" className="eyebrow">{t("lead.setup.size", { defaultValue: "Film size" })}</h4>
      <div className="preset-row" role="radiogroup" aria-labelledby="lead-size-title">
        {sizes.map((key) => {
          const level = ready?.resolutions[key]?.level;
          const fitWord = level === "safe"
            ? t("storyProjects.format.fit.safe", { defaultValue: "Fits" })
            : level === "tight"
              ? t("storyProjects.format.fit.tight", { defaultValue: "Tight" })
              : level === "wontfit"
                ? t("storyProjects.format.fit.wontfit", { defaultValue: "Will not fit" })
                : null;
          const on = project.defaults.resolution === key;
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
      <p className="muted-text lead-setup__size-note">
        {t("lead.setup.sizeNote", { defaultValue: "Fits, Tight and Will not fit say what this computer can make with the film's clips model. Shape, frame rate and models are in Film setup." })}
      </p>
    </section>
  );
}
