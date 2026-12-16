/**
 * A shot's notes from the shot list checks (B1488): one short line each, its fix where one is obvious (new lengths,
 * a new size, or the writer's rewrite offered as Use this / Keep mine by the row) and "Keep as is". Warnings only:
 * nothing is blocked.
 */
import { useTranslation } from "react-i18next";
import type { ShotCheckNote } from "../../../../api/storyboardChecks";
import type { StoryboardProject } from "../../../../types";
import type { UseStoryboardResult } from "../../useStoryboard";
import { fixLabel, keptWith, noteText } from "./checksLogic";
import { PenIcon, WarnIcon } from "./ShotsIcons";

export interface ShotChecksProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  notes: ShotCheckNote[];
  /** The writer's rewrite with this ask (the row shows its suggestion). */
  onRewrite: (ask: string) => void;
  /** Why the writer cannot write now, or null. */
  writerOff: string | null;
  writing: boolean;
}

export function ShotChecks({ story, project, notes, onRewrite, writerOff, writing }: ShotChecksProps) {
  const { t } = useTranslation("studio");
  if (notes.length === 0) return null;
  async function fix(note: ShotCheckNote) {
    const f = note.fix;
    if (!f) return;
    if (f.kind === "lengths") await story.op("set_lengths", { seconds: f.seconds });
    else if (f.kind === "edit") await story.op("edit_shot", { shotId: f.shotId, stillPrompt: f.stillPrompt });
    else onRewrite(f.ask);
  }
  return (
    <ul className="flow-checks" aria-label={t("flow.checks.label", { defaultValue: "Before it is made" })}>
      {notes.map((note) => {
        const label = fixLabel(note, t);
        const rewrite = note.fix?.kind === "rewrite";
        return (
          <li key={note.key} className="flow-checks__note" data-check={note.code}>
            <WarnIcon />
            <p>{noteText(note, project, t)}</p>
            <span className="flow-checks__actions">
              {label ? (
                <button type="button" className={rewrite ? `flow-writer-button${writing ? " is-writing" : ""}` : "secondary-button small-button"}
                  disabled={story.busy || (rewrite && (writerOff !== null || writing))} title={rewrite ? writerOff ?? undefined : undefined}
                  onClick={() => void fix(note)}>
                  {rewrite ? <PenIcon /> : null}
                  {rewrite && writing ? t("flow.shots.writing", { defaultValue: "Writing…" }) : label}
                </button>
              ) : null}
              <button type="button" className="flow-checks__keep" disabled={story.busy}
                onClick={() => void story.op("set_flow", { checksKept: keptWith(project, note.key) })}>
                {t("flow.checks.keep", { defaultValue: "Keep as is" })}
              </button>
            </span>
          </li>
        );
      })}
    </ul>
  );
}
