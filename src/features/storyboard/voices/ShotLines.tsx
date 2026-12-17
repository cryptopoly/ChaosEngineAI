/**
 * A shot's spoken lines on the Shots step (B1489): who says each line (a cast member, or the narrator) and the words.
 * A line is saved when it loses focus or its speaker changes (`set_lines`, one Undo). Each line says whether it is
 * said in the clip (D0260: its speaker is in the picture, so the clip model says it), spoken, needs speaking again (its
 * speaker's voice changed) or not spoken yet; the other lines are spoken on Timeline, each with its speaker's voice.
 */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { CloseIcon, PlusIcon } from "../../../components/icons/ActionIcons";
import type { StoryboardLineArg, StoryboardProject, StoryboardShot } from "../../../types";
import type { UseStoryboardResult } from "../useStoryboard";
import { lineState, speakers } from "./voicesLogic";
import "./voices.css";

export const MAX_LINES = 6;

interface Draft {
  id?: string;
  speaker: string;
  text: string;
}

const drafts = (shot: StoryboardShot): Draft[] => (shot.lines ?? []).map((line) => ({ id: line.id, speaker: line.speaker ?? "", text: line.text }));
const same = (a: Draft[], b: Draft[]) => JSON.stringify(a) === JSON.stringify(b);

export interface ShotLinesProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  shot: StoryboardShot;
  number: number;
}

export function ShotLines({ story, project, shot, number }: ShotLinesProps) {
  const { t } = useTranslation("studio");
  const [rows, setRows] = useState<Draft[]>(() => drafts(shot));
  const saved = useRef<Draft[]>(drafts(shot));
  useEffect(() => {
    // Take what the project now says (an Undo, the writer), unless a line is being typed.
    const next = drafts(shot);
    setRows((current) => (same(current, saved.current) ? next : current));
    saved.current = next;
  }, [shot]);

  const cast = speakers(project);
  const locked = shot.locked;

  function save(next: Draft[]) {
    const kept = next.filter((row) => row.text.trim());
    if (same(kept, saved.current)) return;
    saved.current = kept;
    const lines: StoryboardLineArg[] = kept.map((row) => ({ ...(row.id ? { id: row.id } : {}), speaker: row.speaker || null, text: row.text.trim() }));
    void story.op("set_lines", { shotId: shot.id, lines });
  }

  function change(index: number, patch: Partial<Draft>, now = false) {
    const next = rows.map((row, i) => (i === index ? { ...row, ...patch } : row));
    setRows(next);
    if (now) save(next);
  }

  const stateLabel = (index: number) => {
    const line = shot.lines?.find((l) => l.id === rows[index].id);
    if (!line || line.text !== rows[index].text.trim()) return null;
    const state = lineState(project, line, shot);
    return state === "inClip"
      ? t("flow.lines.inClip", { defaultValue: "Said in the clip" })
      : state === "spoken"
      ? t("flow.lines.spoken", { defaultValue: "Spoken" })
      : state === "stale"
        ? t("flow.lines.stale", { defaultValue: "New voice: speak it again" })
        : t("flow.lines.unspoken", { defaultValue: "Not spoken yet" });
  };

  return (
    <div className="flow-lines" role="group" aria-label={t("flow.lines.of", { defaultValue: "Lines said in shot {n}", n: number })} data-testid="shot-lines">
      <span className="flow-shot__eyebrow">{t("flow.lines.title", { defaultValue: "Spoken lines" })}</span>
      {rows.map((row, index) => (
        <div className="flow-lines__row" key={row.id ?? `new-${index}`}>
          <select
            className="text-input"
            value={row.speaker}
            disabled={locked}
            aria-label={t("flow.lines.whoOf", { defaultValue: "Who says line {i}", i: index + 1 })}
            onChange={(event) => change(index, { speaker: event.target.value }, true)}
          >
            <option value="">{t("flow.lines.narrator", { defaultValue: "Narrator" })}</option>
            {cast.map((ref) => (
              <option key={ref.id} value={ref.id}>{ref.name.trim() || t("flow.shots.unnamed", { defaultValue: "Unnamed" })}</option>
            ))}
          </select>
          <input
            className="text-input"
            value={row.text}
            maxLength={500}
            disabled={locked}
            placeholder={t("flow.lines.placeholder", { defaultValue: "The words, as said" })}
            aria-label={t("flow.lines.textOf", { defaultValue: "Line {i} of shot {n}", i: index + 1, n: number })}
            onChange={(event) => change(index, { text: event.target.value })}
            onBlur={() => save(rows)}
            onKeyDown={(event) => event.key === "Enter" && save(rows)}
          />
          {stateLabel(index) ? <span className="muted-text flow-lines__state">{stateLabel(index)}</span> : null}
          <button
            type="button"
            className="flow-lines__remove"
            disabled={locked}
            aria-label={t("flow.lines.remove", { defaultValue: "Remove line {i}", i: index + 1 })}
            onClick={() => {
              const next = rows.filter((_, i) => i !== index);
              setRows(next);
              save(next);
            }}
          >
            <CloseIcon width={14} height={14} />
          </button>
        </div>
      ))}
      <div className="flow-lines__actions">
        <button
          type="button"
          className="flow-refs__link"
          disabled={locked || rows.length >= MAX_LINES}
          onClick={() => setRows([...rows, { speaker: "", text: "" }])}
        >
          <PlusIcon width={14} height={14} />
          {t("flow.lines.add", { defaultValue: "Add a line" })}
        </button>
      </div>
    </div>
  );
}
