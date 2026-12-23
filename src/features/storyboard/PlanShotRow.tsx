/**
 * One shot on the Plan tab (S8): its picture or clip once it has a take (the take in use, opening large with Use this,
 * More clips from this picture and More pictures under it, with the take count and Variations), its title, length and prompts, editable in place (each saves when it loses focus, as
 * an ordinary edit), and "Rework with the model": a short chat about this shot. The model answers with a new prompt
 * and why; "Use this" applies only the fields it changed, as one edit (Undo works), and the chat can go on from there.
 */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { PlayIcon } from "../../components/icons/ActionIcons";
import type { StoryboardProject, StoryboardShot } from "../../types";
import { shotViewerItems, type ViewerItem, type ViewerTakeActions } from "./MediaViewer";
import { OpenLarge } from "./OpenLarge";
import { ProjectImage, ProjectVideo } from "./ProjectMedia";
import { activeTakeOf } from "./storyboardLogic";
import { VariationsButton, type VariationAction } from "./variations";
import { canMoreClips, canMoreStills, clipsFromPicture, takeNames } from "./variations/variationsLogic";
import type { TFn } from "./qualityText";
import { takeStyle } from "./planLogic";
import { PlanReworkChat } from "./PlanReworkChat";
import { roundSeconds, shotSeconds } from "./planLogic";
import type { UseStoryboardResult } from "./useStoryboard";
import { useCardTabStops } from "./useCardTabStops";
import { useRework } from "./useRework";
import { useUnsavedText } from "./useUnsavedText";
import { useLeadHold } from "./lead/LeadHold";

export interface PlanShotRowProps {
  story: UseStoryboardResult;
  projectId: string;
  shot: StoryboardShot;
  number: number;
  canAsk: boolean;
  /** The row that is the list's one Tab stop (the shot list); the others' fields leave the Tab order. Default true. */
  tabbable?: boolean;
  onModelMissing: () => void;
  /** Opens the shot's Variations panel (the list keeps it), with the count ready for `start`; without it the row
   *  offers no Variations button and its picture opens large with no actions. */
  onVariations?: (start?: { action: VariationAction; takeId?: string }) => void;
}

/**
 * The footer under the row's picture shown large, as the shot card's: Use this and Discard act on the take shown;
 * More clips from this picture and More pictures open the Variations panel with the count ready. `makeOff` is why
 * making is off (the lead holds the project, the shot is locked), or null.
 */
export function planTakeActions(
  shot: StoryboardShot,
  story: Pick<UseStoryboardResult, "op" | "busy">,
  onVariations: (start: { action: VariationAction; takeId?: string }) => void,
  makeOff: string | null,
): ViewerTakeActions {
  const fromPicture = clipsFromPicture(shot);
  return {
    activeTake: shot.activeTake,
    onUse: (takeId) => void story.op("pick_take", { shotId: shot.id, takeId }),
    onMoreClips: canMoreClips(shot) ? (takeId) => onVariations({ action: "more-clips", ...(fromPicture ? { takeId } : {}) }) : undefined,
    fromPicture,
    onMorePictures: canMoreStills(shot) ? () => onVariations({ action: "more-stills" }) : undefined,
    onDiscard: (takeId) => void story.op("remove_takes", { shotId: shot.id, takeIds: [takeId] }),
    makeOff,
    disabled: story.busy,
  };
}

/**
 * For a viewer that steps through several shots (the Board, the Overview's sheet): the footer for the item on screen,
 * acting on that item's shot as `planTakeActions` does. Making is off while the lead holds the project (`hold`) or the
 * shot is locked. No footer for an item that is not a shot's take (a cast picture).
 */
export function shotItemTakeActions(
  project: Pick<StoryboardProject, "shots">,
  story: Pick<UseStoryboardResult, "op" | "busy">,
  hold: string | null,
  t: TFn,
  onVariations: (shotId: string, start: { action: VariationAction; takeId?: string }) => void,
): (item: ViewerItem) => ViewerTakeActions | undefined {
  return (item) => {
    const index = project.shots.findIndex((shot) => shot.id === item.shotId);
    if (index < 0 || !item.takeId) return undefined;
    const shot = project.shots[index];
    const locked = shot.locked ? t("variations.locked", { defaultValue: "Shot {n} is locked. Unlock it to make variations.", n: index + 1 }) : null;
    return planTakeActions(shot, story, (start) => onVariations(shot.id, start), hold ?? locked);
  };
}

/** The shot's take in use as the row's picture (its still, else its clip) and what opening it large steps through. */
function PlanShotPicture({ projectId, shot, number, takeActions }: { projectId: string; shot: StoryboardShot; number: number; takeActions?: ViewerTakeActions }) {
  const { t } = useTranslation("studio");
  const take = activeTakeOf(shot);
  const shotName = t("board.shot.untitled", { defaultValue: "Shot {n}", n: number });
  const takeName = takeNames(t as unknown as TFn, shot);
  const viewer = shotViewerItems(shot, (_n, item) => `${shotName} · ${takeName(item.id)}`);
  if (!take || (!take.still && !take.clip)) {
    return <span className="plan-shot__picture plan-shot__picture--empty" aria-hidden="true" />;
  }
  return (
    <OpenLarge projectId={projectId} items={viewer.items} start={viewer.start} className="plan-shot__picture" takeActions={takeActions}
      label={t("viewer.openShot", { defaultValue: "Open shot {n} large", n: number })}>
      {take.still ? (
        <ProjectImage projectId={projectId} rel={take.still} version={take.hashes.still} className="plan-shot__thumb" thumb={256} />
      ) : (
        <ProjectVideo projectId={projectId} rel={take.clip} version={take.hashes.clip} className="plan-shot__thumb" />
      )}
      {take.clip ? <span className="plan-shot__play" aria-hidden="true"><PlayIcon width={14} height={14} /></span> : null}
    </OpenLarge>
  );
}

export function PlanShotRow({ story, projectId, shot, number, canAsk, tabbable = true, onModelMissing, onVariations }: PlanShotRowProps) {
  const { t } = useTranslation("studio");
  const rowRef = useRef<HTMLLIElement>(null);
  useCardTabStops(rowRef, tabbable);
  const [fields, setFields] = useState({ title: shot.title, stillPrompt: shot.stillPrompt, motionPrompt: shot.motionPrompt, seconds: shotSeconds(shot.seconds) });
  const saved = useRef({ title: shot.title, stillPrompt: shot.stillPrompt, motionPrompt: shot.motionPrompt, seconds: roundSeconds(shot.seconds) });
  useEffect(() => {
    // Take what the project now says (an Undo, a rework, the direction chat), but keep a field being typed in.
    const next = { title: shot.title, stillPrompt: shot.stillPrompt, motionPrompt: shot.motionPrompt, seconds: roundSeconds(shot.seconds) };
    const before = saved.current; // read now: the updater below runs later, after `saved` has moved on
    setFields((current) => ({
      title: current.title === before.title ? next.title : current.title,
      stillPrompt: current.stillPrompt === before.stillPrompt ? next.stillPrompt : current.stillPrompt,
      motionPrompt: current.motionPrompt === before.motionPrompt ? next.motionPrompt : current.motionPrompt,
      seconds: Number(current.seconds) === before.seconds ? shotSeconds(next.seconds) : current.seconds,
    }));
    saved.current = next;
  }, [shot.title, shot.stillPrompt, shot.motionPrompt, shot.seconds]);

  const [open, setOpen] = useState(false);
  // The chat model is the lead's while it works (D0230): no second conversation with it.
  const hold = useLeadHold();
  const rework = useRework(story, projectId, shot, canAsk && hold === null, onModelMissing);

  // Each field keeps its text when the save is refused (S-O): the latest shows, with "Put it back" under it.
  const textField = (key: "title" | "stillPrompt" | "motionPrompt") => ({
    text: fields[key],
    saved: shot[key],
    dirty: fields[key] !== shot[key],
    send: (text: string) => story.op("edit_shot", { shotId: shot.id, [key]: text }),
    restore: (text: string) => setFields((current) => ({ ...current, [key]: text })),
  });
  const unsaved = {
    title: useUnsavedText(`plan:${shot.id}:title`, textField("title")),
    stillPrompt: useUnsavedText(`plan:${shot.id}:stillPrompt`, textField("stillPrompt")),
    motionPrompt: useUnsavedText(`plan:${shot.id}:motionPrompt`, textField("motionPrompt")),
  };
  const unsavedSeconds = useUnsavedText(`plan:${shot.id}:seconds`, {
    text: fields.seconds,
    saved: shotSeconds(shot.seconds),
    dirty: Number(fields.seconds) !== roundSeconds(shot.seconds),
    send: (text) => story.op("edit_shot", { shotId: shot.id, seconds: Math.round(Number(text) * 10) / 10 }),
    restore: (text) => setFields((current) => ({ ...current, seconds: text })),
  });

  function save(key: "title" | "stillPrompt" | "motionPrompt") {
    const value = fields[key];
    if (value === saved.current[key]) return;
    saved.current = { ...saved.current, [key]: value };
    unsaved[key].save(value);
  }

  function saveSeconds() {
    const value = Math.round(Number(fields.seconds) * 10) / 10;
    if (!Number.isFinite(value) || value < 0.5 || value > 60) {
      setFields((current) => ({ ...current, seconds: shotSeconds(saved.current.seconds) }));
      return;
    }
    if (value === saved.current.seconds) return;
    saved.current = { ...saved.current, seconds: value };
    unsavedSeconds.save(String(value));
  }
  const style = takeStyle(shot);
  const rowId = `plan-shot-${shot.id}`;
  const takeActions = onVariations
    ? planTakeActions(shot, story, onVariations, hold ?? (shot.locked ? t("variations.locked", { defaultValue: "Shot {n} is locked. Unlock it to make variations.", n: number }) : null))
    : undefined;
  const lastSuggestion = rework.waiting;

  return (
    <li
      ref={rowRef}
      className={`plan-shot${open ? " is-open" : ""}${shot.locked ? " is-locked" : ""}`}
      data-plan-shot-id={shot.id}
      tabIndex={tabbable ? 0 : -1}
      // The number is drawn aria-hidden and the title is a field: name the row "Shot 3 · Title" for a screen reader.
      aria-label={shot.title ? `${t("board.shot.untitled", { defaultValue: "Shot {n}", n: number })} · ${shot.title}` : t("board.shot.untitled", { defaultValue: "Shot {n}", n: number })}
    >
      <span className="plan-number" aria-hidden="true">{number}</span>
      <div className="plan-shot__media">
        <PlanShotPicture projectId={projectId} shot={shot} number={number} takeActions={takeActions} />
        {shot.takes.length > 0 ? (
          <div className="plan-shot__takes">
            <span className="muted-text">{t("board.takes.count", { defaultValue: "{n, plural, one {# take} other {# takes}}", n: shot.takes.length })}</span>
            {/* The count is beside it already. */}
            {onVariations ? <VariationsButton shot={shot} onOpen={() => onVariations()} showCount={false} /> : null}
          </div>
        ) : null}
      </div>
      <div className="plan-shot__main">
        <div className="plan-shot__top">
          <input
            className="text-input plan-shot__title"
            value={fields.title}
            maxLength={200}
            disabled={shot.locked}
            placeholder={t("board.shot.untitled", { defaultValue: "Shot {n}", n: number })}
            aria-label={t("board.plan.field.titleOf", { defaultValue: "Title of shot {n}", n: number })}
            onChange={(event) => setFields({ ...fields, title: event.target.value })}
            onBlur={() => save("title")}
            onKeyDown={(event) => event.key === "Enter" && save("title")}
          />
          <label className="plan-shot__seconds">
            <input
              className="text-input"
              type="number"
              inputMode="decimal"
              min={0.5}
              max={60}
              step={0.5}
              value={fields.seconds}
              disabled={shot.locked}
              aria-label={t("board.plan.field.secondsOf", { defaultValue: "Length of shot {n} in seconds", n: number })}
              onChange={(event) => setFields({ ...fields, seconds: event.target.value })}
              onBlur={saveSeconds}
              onKeyDown={(event) => event.key === "Enter" && saveSeconds()}
            />
            <span aria-hidden="true">s</span>
          </label>
          {shot.locked ? <span className="badge muted">{t("board.plan.locked", { defaultValue: "Locked" })}</span> : null}
          {style ? (
            <span className="badge subtle" title={style === "pictures" ? t("board.style.usedPicturesHint", { defaultValue: "The still model took the style pictures as references." }) : t("board.style.usedWordsHint", { defaultValue: "The still model cannot take reference pictures, so the style went into the prompt as words." })}>
              {style === "pictures" ? t("board.style.usedPictures", { defaultValue: "Style as pictures" }) : t("board.style.usedWords", { defaultValue: "Style as words" })}
            </span>
          ) : null}
        </div>
        {unsaved.title.notice}
        {unsavedSeconds.notice}
        <textarea
          className="text-area plan-shot__prompt"
          rows={3}
          maxLength={4000}
          value={fields.stillPrompt}
          disabled={shot.locked}
          placeholder={t("board.plan.field.stillPlaceholder", { defaultValue: "What the picture shows: subject, place, light, framing" })}
          aria-label={t("board.plan.field.stillOf", { defaultValue: "Picture prompt of shot {n}", n: number })}
          onChange={(event) => setFields({ ...fields, stillPrompt: event.target.value })}
          onBlur={() => save("stillPrompt")}
        />
        {unsaved.stillPrompt.notice}
        <textarea
          className="text-area plan-shot__motion"
          rows={1}
          maxLength={4000}
          value={fields.motionPrompt}
          disabled={shot.locked}
          placeholder={t("board.plan.field.motionPlaceholder", { defaultValue: "What moves, and how the camera moves" })}
          aria-label={t("board.plan.field.motionOf", { defaultValue: "Movement prompt of shot {n}", n: number })}
          onChange={(event) => setFields({ ...fields, motionPrompt: event.target.value })}
          onBlur={() => save("motionPrompt")}
        />
        {unsaved.motionPrompt.notice}
        <div className="plan-shot__actions">
          <button
            type="button"
            className="secondary-button plan-shot__rework"
            aria-expanded={open}
            aria-controls={`${rowId}-chat`}
            disabled={shot.locked || (hold !== null && !open)}
            title={hold ?? undefined}
            onClick={() => setOpen(!open)}
          >
            {open ? t("board.plan.rework.close", { defaultValue: "Close" }) : t("board.plan.rework.open", { defaultValue: "Rework with the model" })}
          </button>
          {!open && lastSuggestion ? <span className="muted-text">{t("board.plan.rework.waiting", { defaultValue: "A suggestion is waiting" })}</span> : null}
        </div>

        {open ? (
          <PlanReworkChat id={`${rowId}-chat`} shot={shot} number={number} rework={rework} busy={story.busy} onClose={() => setOpen(false)} />
        ) : null}
      </div>
    </li>
  );
}
