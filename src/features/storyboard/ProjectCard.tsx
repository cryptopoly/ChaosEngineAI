/** One project on the Projects list: up to three stills, the numbers, open on click or Enter, and a menu. */
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import { ActionMenu } from "../../components/ActionMenu";
import { resolutionText } from "./formatLogic";
import { ProjectImage, ProjectVideo } from "./ProjectMedia";
import { filmLength, lengthWords } from "./filmLength";
import { emptyThumbState, relativeTime, staleCount, thumbnailOf } from "./storyboardLogic";
import { cardStatus, type CardRender, type ProjectCardData } from "./useStoryboardProjects";

export interface ProjectCardProps {
  card: ProjectCardData;
  now: number;
  onOpen: () => void;
  onExport: () => void;
  onRename: () => void;
  onDelete: () => void;
  exporting?: boolean;
  /** D0224: the name of the project this one is a variant of, when it is one and that project is still there. */
  variantOfName?: string | null;
}

function emptyThumbText(t: TFunction<"studio">, state: ReturnType<typeof emptyThumbState>): string {
  if (state === "noShots") return t("storyProjects.card.noShots", { defaultValue: "no shots yet" });
  if (state === "noTakes") return t("storyProjects.card.noTakes", { defaultValue: "no pictures yet" });
  return t("storyProjects.card.noPreview", { defaultValue: "no preview" });
}

/** "Making clips, 3 of 7" or "Clips paused, 3 of 7 made" (design review M2). */
export function renderText(t: TFunction<"studio">, render: CardRender): string {
  const { n, total } = render;
  if (render.step === "pictures") {
    return render.state === "paused"
      ? t("storyProjects.card.status.picturesPaused", { defaultValue: "Pictures paused, {n} of {total} made", n, total })
      : t("storyProjects.card.status.makingPictures", { defaultValue: "Making pictures, {n} of {total}", n, total });
  }
  return render.state === "paused"
    ? t("storyProjects.card.status.clipsPaused", { defaultValue: "Clips paused, {n} of {total} made", n, total })
    : t("storyProjects.card.status.makingClips", { defaultValue: "Making clips, {n} of {total}", n, total });
}

export function ProjectCard({ card, now, onOpen, onExport, onRename, onDelete, exporting, variantOfName }: ProjectCardProps) {
  const { t, i18n } = useTranslation("studio");
  const { project, timeline } = card;
  const menuLabel = t("storyProjects.moreActionsFor", { defaultValue: "More actions for {name}", name: card.name });

  const status = cardStatus(card);

  if (!project) {
    return (
      <article className="project-card project-card--error" aria-label={card.name}>
        <h3 className="project-card__title">{card.name}</h3>
        <p className="project-card__note">{t("storyProjects.missing", { defaultValue: "This project's folder was moved or deleted." })}</p>
        <details className="debug-details">
          <summary>{t("error.technicalDetails", { defaultValue: "Technical details" })}</summary>
          <pre>{card.error}</pre>
        </details>
      </article>
    );
  }

  const thumbs = project.shots
    .map((shot) => ({ shot, thumb: thumbnailOf(shot) }))
    .filter((entry) => entry.thumb !== null)
    .slice(0, 3);
  const stale = staleCount(project);
  const shots = project.shots.length;
  const d = project.defaults;
  const format = `${d.exportPreset} · ${resolutionText(d)} · ${d.fps} fps`;

  return (
    <article className={`project-card${project.variantOf ? " project-card--variant" : ""}`} aria-label={card.name}>
      <button
        type="button"
        className="project-card__open"
        aria-label={t("storyProjects.openNamed", { defaultValue: "Open {name}", name: card.name })}
        onClick={onOpen}
      >
        <span className="project-card__thumbs" aria-hidden="true">
          {thumbs.length === 0 ? (
            <span className="project-card__thumb-empty">{emptyThumbText(t, emptyThumbState(project))}</span>
          ) : (
            thumbs.map(({ shot, thumb }) =>
              thumb?.kind === "clip" ? (
                <ProjectVideo key={shot.id} projectId={project.id} rel={thumb.path} version={shot.activeTake} className="project-card__thumb" />
              ) : (
                <ProjectImage key={shot.id} projectId={project.id} rel={thumb?.path ?? null} version={shot.activeTake} className="project-card__thumb" thumb={256} />
              ),
            )
          )}
        </span>
      </button>
      <div className="project-card__head">
        <h3 className="project-card__title" title={card.name}>{card.name}</h3>
        <ActionMenu
          label={menuLabel}
          items={[
            { id: "rename", label: t("storyProjects.menu.rename", { defaultValue: "Rename" }), onSelect: onRename },
            {
              id: "export",
              label: exporting ? t("storyProjects.exporting", { defaultValue: "Exporting…" }) : t("storyProjects.exportBundle", { defaultValue: "Export bundle" }),
              onSelect: onExport,
              disabled: exporting,
            },
            { id: "delete", label: t("storyProjects.menu.delete", { defaultValue: "Delete" }), onSelect: onDelete, danger: true },
          ]}
        />
      </div>
      {project.variantOf ? (
        <p className="project-card__meta project-card__variant">
          {variantOfName
            ? t("storyProjects.card.variantOf", { defaultValue: "Variant of {name}", name: variantOfName })
            : t("storyProjects.card.variant", { defaultValue: "Variant" })}
        </p>
      ) : null}
      <p className="project-card__meta">
        {shots === 0
          ? t("storyProjects.card.zeroShotsFormat", { defaultValue: "0 shots · {format}", format })
          : t("storyProjects.card.metaLength", {
              defaultValue: "{shots, plural, one {# shot} other {# shots}} · {length} · {format}",
              shots,
              length: lengthWords(t, filmLength(project, timeline)),
              format,
            })}
        {stale > 0 ? (
          <span className="badge warning project-card__stale">
            {t("storyProjects.card.stale", { defaultValue: "{n} stale", n: stale })}
          </span>
        ) : null}
      </p>
      <p className="project-card__meta project-card__edited">
        <span className="project-card__status">
          {status === "render" && card.render
            ? renderText(t, card.render)
            : status === "working"
            ? t("storyProjects.card.status.rest", { defaultValue: "Doing the rest" })
            : status === "needsYou"
              ? t("storyProjects.card.status.needsYou", { defaultValue: "Needs you" })
              : status === "paused"
                ? t("storyProjects.card.status.stopped", { defaultValue: "Stopped" })
                : status === "exported"
                  ? t("storyProjects.card.status.exported", { defaultValue: "Exported" })
                  : status === "ready"
                    ? t("storyProjects.card.status.ready", { defaultValue: "Ready to start" })
                    : t("storyProjects.card.status.inProgress", { defaultValue: "In progress" })}
        </span>
        {t("storyProjects.card.edited", {
          defaultValue: "edited {when}",
          when: relativeTime(card.recency, now, i18n.language),
        })}
      </p>
    </article>
  );
}
