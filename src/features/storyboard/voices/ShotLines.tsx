/**
 * A shot's spoken lines on the Shots step (B1489): who says each line (a cast member, or the narrator) and the words.
 * Each line saves itself like the shot's other words (`useTypedText`, ST-11), into the shot's list as it is then
 * (`set_lines`, one Undo). Each line says whether it is said in the clip (D0260: its speaker is in the picture, so the
 * clip model says it), spoken, needs speaking again (its speaker's voice changed) or not spoken yet; the other lines
 * are spoken on Timeline, each with its speaker's voice.
 */
import { useEffect, useState, useSyncExternalStore } from "react";
import { useTranslation } from "react-i18next";
import { CloseIcon, PlusIcon } from "../../../components/icons/ActionIcons";
import type { StoryboardProject, StoryboardShot } from "../../../types";
import { useTypedText } from "../flow/useTypedText";
import { fieldText, lineParts, lineText, newLineId, withLine } from "../typedWords";
import type { UseStoryboardResult } from "../useStoryboard";
import { lineState, speakers } from "./voicesLogic";
import "./voices.css";

export const MAX_LINES = 6;

export interface ShotLinesProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  shot: StoryboardShot;
  number: number;
}

export function ShotLines({ story, project, shot, number }: ShotLinesProps) {
  const { t } = useTranslation("studio");
  // Lines added here that have no words yet.
  const [added, setAdded] = useState<string[]>([]);
  // Lines typed, changed or removed here that the project does not have so yet.
  const read = () => story.typed?.unsaved(`lines:${shot.id}:`) ?? "[]";
  const unsaved = new Map(JSON.parse(useSyncExternalStore(story.typed?.subscribe ?? noStore, read, read)) as Array<[string, string]>);
  useEffect(() => setAdded((ids) => ids.filter((id) => !shot.lines?.some((line) => line.id === id))), [shot]);

  let rows: Array<{ id: string }> = (shot.lines ?? []).map(({ id }) => ({ id }));
  for (const id of [...unsaved.keys(), ...added]) if (!rows.some((row) => row.id === id)) rows = withLine(rows, { id });
  const shown = rows.filter(({ id }) => added.includes(id) || unsaved.get(id) !== "");

  return (
    <div className="flow-lines" role="group" aria-label={t("flow.lines.of", { defaultValue: "Lines said in shot {n}", n: number })} data-testid="shot-lines">
      <span className="flow-shot__eyebrow">{t("flow.lines.title", { defaultValue: "Spoken lines" })}</span>
      {rows.map((row) => (
        <LineRow
          key={row.id}
          story={story}
          project={project}
          shot={shot}
          number={number}
          id={row.id}
          index={shown.indexOf(row)}
          onRemove={() => setAdded((ids) => ids.filter((id) => id !== row.id))}
        />
      ))}
      <div className="flow-lines__actions">
        <button
          type="button"
          className="flow-refs__link"
          disabled={shot.locked || shown.length >= MAX_LINES}
          onClick={() => setAdded([...added, newLineId()])}
        >
          <PlusIcon width={14} height={14} />
          {t("flow.lines.add", { defaultValue: "Add a line" })}
        </button>
      </div>
    </div>
  );
}

const noStore = () => () => undefined;

/** One line; `index` below 0: it was removed here, and only what is left to say about that shows. */
function LineRow({ story, project, shot, number, id, index, onRemove }: ShotLinesProps & { id: string; index: number; onRemove: () => void }) {
  const { t } = useTranslation("studio");
  const cast = speakers(project);
  const narrator = t("flow.lines.narrator", { defaultValue: "Narrator" });
  const nameOf = (ref: (typeof cast)[number]) => ref.name.trim() || t("flow.shots.unnamed", { defaultValue: "Unnamed" });
  const field = useTypedText({
    story,
    id: `lines:${shot.id}:${id}`,
    value: fieldText(project, `lines:${shot.id}:${id}`) ?? "",
    // A line without words is not saved while it is typed; "" removes it.
    clean: (text) => {
      const { speaker, words } = lineParts(text);
      const said = words.replace(/\s+/g, " ").trim();
      return said ? lineText(speaker, said) : text && null;
    },
    show: (text) => {
      const { speaker, words } = lineParts(text);
      const ref = cast.find((one) => one.id === speaker);
      return words && t("flow.lines.said", { defaultValue: "{who}: {words}", who: ref ? nameOf(ref) : narrator, words });
    },
  });
  const { speaker, words } = lineParts(field.text);
  const locked = shot.locked;
  const line = shot.lines?.find((one) => one.id === id);

  function stateLabel() {
    if (!line || line.text !== words.trim()) return null;
    const state = lineState(project, line, shot);
    return state === "inClip"
      ? t("flow.lines.inClip", { defaultValue: "Said in the clip" })
      : state === "spoken"
      ? t("flow.lines.spoken", { defaultValue: "Spoken" })
      : state === "stale"
        ? t("flow.lines.stale", { defaultValue: "New voice: speak it again" })
        : t("flow.lines.unspoken", { defaultValue: "Not spoken yet" });
  }

  /** The words were left: they are saved, and a line emptied by hand goes. */
  function leave() {
    if (words.trim()) field.field.onBlur();
    else if (line) field.put("");
  }

  if (index < 0) return <>{field.notice}</>;
  return (
    <>
      <div className="flow-lines__row">
        <select
          className="text-input"
          value={speaker}
          disabled={locked}
          aria-label={t("flow.lines.whoOf", { defaultValue: "Who says line {i}", i: index + 1 })}
          onChange={(event) => {
            field.type(lineText(event.target.value, words));
            if (words.trim()) field.field.onBlur();
          }}
        >
          <option value="">{narrator}</option>
          {cast.map((ref) => (
            <option key={ref.id} value={ref.id}>{nameOf(ref)}</option>
          ))}
        </select>
        <input
          {...field.field}
          className="text-input"
          value={words}
          maxLength={500}
          disabled={locked}
          placeholder={t("flow.lines.placeholder", { defaultValue: "The words, as said" })}
          aria-label={t("flow.lines.textOf", { defaultValue: "Line {i} of shot {n}", i: index + 1, n: number })}
          onChange={(event) => field.type(lineText(speaker, event.target.value))}
          onBlur={leave}
          onKeyDown={(event) => event.key === "Enter" && !event.nativeEvent.isComposing && leave()}
        />
        {stateLabel() ? <span className="muted-text flow-lines__state">{stateLabel()}</span> : null}
        <button
          type="button"
          className="flow-lines__remove"
          disabled={locked}
          aria-label={t("flow.lines.remove", { defaultValue: "Remove line {i}", i: index + 1 })}
          onClick={() => {
            onRemove();
            field.put("");
          }}
        >
          <CloseIcon width={14} height={14} />
        </button>
      </div>
      {field.notice}
    </>
  );
}
