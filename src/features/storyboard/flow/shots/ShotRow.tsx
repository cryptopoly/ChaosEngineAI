/**
 * One shot on the Shots step: its picture (once it has one), title and length, "What we see" and "What moves" edited in
 * place (each saves itself when the typing stops, as an ordinary edit: `useTypedText`), who is in it (the cast chips,
 * `set_shot_cast`), and its tools: Rewrite (the writer's version, offered as Use this / Keep mine), Extend (a new shot
 * that starts from this one's last frame), move up or down, remove. A shot with no words is marked: Make leaves it
 * out. The shot list checks' notes on this shot (B1488) sit under its title, each with its fix and "Keep as is".
 */
import { useId, useState } from "react";
import { useTranslation } from "react-i18next";
import type { ShotCheckNote } from "../../../../api/storyboardChecks";
import { reworkStoryboardShot, type StoryboardRework } from "../../../../api/storyboardPlan";
import { CheckIcon, ChevronDownIcon, ChevronUpIcon, CloseIcon, MinusIcon, PlusIcon, LockIcon, UnlockIcon } from "../../../../components/icons/ActionIcons";
import type { StoryboardProject, StoryboardShot } from "../../../../types";
import { OffReason } from "../../OffReason";
import { ProjectImage } from "../../ProjectMedia";
import { activeTakeOf } from "../../storyboardLogic";
import { failureOf } from "../../usePlan";
import type { UseStoryboardResult } from "../../useStoryboard";
import { makingSlots } from "../pictures/makingLogic";
import { useTextLimit } from "../useTextLimit";
import { useTypedText } from "../useTypedText";
import { ShotChecks } from "./ShotChecks";
import { ExtendIcon, PenIcon, WarnIcon } from "./ShotsIcons";
import { castChoices, castIdsOf, movedOrder, noWordsYet, rewriteEdit, toggledCast } from "./shotsLogic";
import { ShotLines } from "../../voices/ShotLines";

export interface ShotRowProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  shot: StoryboardShot;
  number: number;
  /** The longest shot this computer renders at the film's size. */
  cap: number;
  /** A chat model is loaded and the lead does not hold it. */
  canAsk: boolean;
  /** Why the writer is not free (the lead holds the chat model), or null. */
  hold: string | null;
  /** Why the writer cannot write (no chat model loaded or installed), or null. */
  noWriter?: string | null;
  onModelMissing: () => void;
  /** The shot list checks' notes on this shot (B1488). */
  notes?: ShotCheckNote[];
  /** Its made clip's length on the timeline, when that differs from its planned seconds (STUDIO-5). */
  madeSeconds?: number | null;
}

type TextKey = "title" | "stillPrompt" | "motionPrompt";

export function ShotRow({ story, project, shot, number, cap, canAsk, hold, noWriter = null, onModelMissing, notes = [], madeSeconds = null }: ShotRowProps) {
  const { t } = useTranslation("studio");
  const typed = (key: TextKey) => ({ story, id: `shots:${shot.id}:${key}`, value: shot[key] });
  const title = useTypedText(typed("title"));
  const stillPrompt = useTypedText(typed("stillPrompt"));
  const motionPrompt = useTypedText(typed("motionPrompt"));
  const seeLimit = useTextLimit(stillPrompt.text, 4000);
  const movesLimit = useTextLimit(motionPrompt.text, 4000);

  const [suggestion, setSuggestion] = useState<StoryboardRework | null>(null);
  const [writing, setWriting] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  async function rewrite(ask = "") {
    if (!canAsk) {
      onModelMissing();
      return;
    }
    setWriting(true);
    setProblem(null);
    try {
      // An empty ask is the planner's Rewrite: the same moment, written again, at the same length. A check's fix
      // asks for the same, without what it flagged.
      setSuggestion(await reworkStoryboardShot(project.id, shot.id, ask, []));
    } catch (err) {
      const failure = failureOf(err);
      if (failure.code === "no-model") onModelMissing();
      setProblem(failure.message);
    } finally {
      setWriting(false);
    }
  }
  async function applySuggestion() {
    if (!suggestion) return;
    const args = rewriteEdit(shot, suggestion.shot);
    if (args && !(await story.op("edit_shot", args as { shotId: string }))) return;
    setSuggestion(null);
  }

  const ids = project.shots.map((s) => s.id);
  const index = number - 1;
  const previous = shot.startFrom === "previous-shot" && index > 0 ? index : null;
  const cast = castChoices(project);
  const inShot = castIdsOf(project, shot);
  const blank = noWordsYet(shot);
  const take = activeTakeOf(shot);
  const name = t("flow.shots.shotN", { defaultValue: "Shot {n}", n: number });
  const locked = shot.locked;
  // Why Rewrite is off, beside it (STUDIO-1). A locked shot already shows its Locked badge.
  const whyId = useId();
  const rewriteWhy = writing || locked ? null : hold !== null
    ? t("flow.shots.whyLead", { defaultValue: "The lead is at work" })
    : noWriter !== null ? t("flow.shots.whyWriter", { defaultValue: "Needs a chat model" }) : null;
  const runs = [story.batch, ...(story.waitingRuns ?? [])];
  const making = [...makingSlots(runs, shot, "still"), ...makingSlots(runs, shot, "clip")].some((slot) => slot.state !== "paused");
  const heldBy = hold ?? (making ? t("flow.timeline.heldByBatch", { defaultValue: "Wait for the shots being made." }) : null);
  // Once used, the lock's button stays as the way back, so the focus has somewhere to be, and the change is said.
  const [lockUsed, setLockUsed] = useState(false);
  const setSeconds = (value: number) => void story.op("edit_shot", { shotId: shot.id, seconds: Math.round(value * 10) / 10 });

  return (
    <li className={`flow-shot${blank ? " is-blank" : ""}`} data-shot-id={shot.id} aria-label={shot.title ? `${name} · ${shot.title}` : name}>
      <span className="flow-shot__n" aria-hidden="true">{number}</span>
      <div className="flow-shot__thumb">
        {take?.still ? (
          <ProjectImage projectId={project.id} rel={take.still} version={take.hashes.still} thumb={256} />
        ) : previous ? (
          // An Extend shot makes no picture of its own (review m6): it starts from the end of the shot before.
          t("flow.shots.fromShot", { defaultValue: "From shot {n}", n: previous })
        ) : (
          t("flow.shots.noPicture", { defaultValue: "No picture yet" })
        )}
      </div>
      <div className="flow-shot__body">
        <div className="flow-shot__top">
          <input
            className="text-input"
            {...title.field}
            maxLength={200}
            disabled={locked}
            placeholder={name}
            aria-label={t("flow.shots.titleOf", { defaultValue: "Title of shot {n}", n: number })}
            onKeyDown={(event) => event.key === "Enter" && title.save()}
          />
          <span className="flow-stepper" role="group" aria-label={t("flow.shots.lengthOf", { defaultValue: "Length of shot {n}", n: number })}>
            <button type="button" data-pair="length" aria-label={t("flow.shots.shorter", { defaultValue: "Shorter" })} disabled={locked || shot.seconds <= 1}
              onClick={() => setSeconds(Math.max(1, shot.seconds - 1))}>
              <MinusIcon width={14} height={14} />
            </button>
            <output>{t("flow.shots.seconds", { defaultValue: "{n} s", n: Math.round(shot.seconds * 10) / 10 })}</output>
            <button type="button" data-pair="length" aria-label={t("flow.shots.longer", { defaultValue: "Longer" })} disabled={locked || shot.seconds >= cap}
              onClick={() => setSeconds(Math.min(cap, shot.seconds + 1))}>
              <PlusIcon width={14} height={14} />
            </button>
          </span>
          {madeSeconds !== null ? (
            <span className="muted-text flow-shot__made" data-testid="shot-made">
              {t("flow.shots.clipMade", { defaultValue: "clip {n} s", n: madeSeconds })}
            </span>
          ) : null}
          {locked || lockUsed ? (
            <>
              {locked ? <span key="badge" className="badge muted">{t("flow.shots.locked", { defaultValue: "Locked" })}</span> : null}
              {/* The one place a shot is unlocked (FE-1): the other steps send people here. */}
              <button type="button" className="secondary-button small-button" disabled={heldBy !== null} aria-describedby={heldBy ? `${whyId}-lock` : undefined}
                onClick={() => {
                  setLockUsed(true);
                  void story.op("lock", { shotId: shot.id, locked: !locked });
                }}>
                {locked ? <UnlockIcon width={14} height={14} /> : <LockIcon width={14} height={14} />}
                {locked ? t("board.shot.unlock", { defaultValue: "Unlock this shot" }) : t("board.shot.lock", { defaultValue: "Lock this shot" })}
              </button>
              <OffReason id={`${whyId}-lock`} text={heldBy} />
              <span className="sr-only" role="status">
                {!lockUsed ? null : locked
                  ? t("flow.shots.nowLocked", { defaultValue: "Shot {n} is locked.", n: number })
                  : t("flow.shots.nowUnlocked", { defaultValue: "Shot {n} is unlocked.", n: number })}
              </span>
            </>
          ) : null}
        </div>
        {title.notice}
        <ShotChecks story={story} project={project} notes={notes} onRewrite={(ask) => void rewrite(ask)}
          writerOff={locked ? t("flow.shots.locked", { defaultValue: "Locked" }) : hold ?? noWriter} writing={writing} />
        {blank ? (
          <span className="flow-shot__blank" role="note">
            <WarnIcon />
            {t("flow.shots.blank", { defaultValue: "No words yet, so this shot cannot be made. Write what we see." })}
          </span>
        ) : null}
        {previous ? (
          <span className="flow-shot__carries">
            <ExtendIcon />
            {t("flow.shots.carries", { defaultValue: "Carries on from the end of shot {n}.", n: previous })}
          </span>
        ) : null}
        <div className="flow-shot__fields">
          {previous ? (
            <p className="flow-shot__carry-note">
              {t("flow.shots.carryPicture", { defaultValue: "Its picture is the last frame of shot {n}.", n: previous })}
            </p>
          ) : (
            <label>
              {t("flow.shots.see", { defaultValue: "What we see" })}
              <textarea className="text-area" rows={3} {...seeLimit.field} {...stillPrompt.field} disabled={locked} aria-describedby={seeLimit.noticeId}
                placeholder={t("flow.shots.seePlaceholder", { defaultValue: "Who, where, light, framing" })}
                aria-label={t("flow.shots.seeOf", { defaultValue: "What we see in shot {n}", n: number })} />
              {seeLimit.notice}
              {stillPrompt.notice}
            </label>
          )}
          <label>
            {t("flow.shots.moves", { defaultValue: "What moves" })}
            <textarea className="text-area" rows={3} {...movesLimit.field} {...motionPrompt.field} disabled={locked} aria-describedby={movesLimit.noticeId}
              placeholder={t("flow.shots.movesPlaceholder", { defaultValue: "What moves, and how the camera moves" })}
              aria-label={t("flow.shots.movesOf", { defaultValue: "What moves in shot {n}", n: number })} />
            {movesLimit.notice}
            {motionPrompt.notice}
          </label>
        </div>
        <div className="flow-shot__tools" role="group" aria-label={t("flow.shots.castOf", { defaultValue: "Who is in shot {n}", n: number })}>
          <span className="flow-shot__eyebrow">{t("flow.shots.inShot", { defaultValue: "In this shot" })}</span>
          {cast.length > 0 ? (
            cast.map((reference) => {
              const on = inShot.includes(reference.id);
              const label = reference.name.trim() || t("flow.shots.unnamed", { defaultValue: "Unnamed" });
              return (
                <button key={reference.id} type="button" className="flow-cast-toggle" aria-pressed={on} disabled={locked}
                  onClick={() => void story.op("set_shot_cast", { shotId: shot.id, characters: toggledCast(inShot, reference.id) })}>
                  {/* In: a tick and a solid fill; out: a dashed outline; no picture: the initial (design review m2). */}
                  {reference.images[0] ? (
                    <ProjectImage projectId={project.id} rel={reference.images[0].path} version={reference.images[0].hash} thumb={128} />
                  ) : (
                    <span className="flow-cast-toggle__blank" aria-hidden="true">{label.slice(0, 1).toUpperCase()}</span>
                  )}
                  {label}
                  {on ? <CheckIcon className="flow-cast-toggle__tick" width={14} height={14} aria-hidden="true" /> : null}
                </button>
              );
            })
          ) : (
            <span className="muted-text">{t("flow.shots.noCast", { defaultValue: "No cast. Add characters in Cast to choose them here." })}</span>
          )}
        </div>
        <ShotLines story={story} project={project} shot={shot} number={number} />
        {shot.seconds >= cap ? (
          <p className="muted-text">
            {t("flow.shots.atCap", { defaultValue: "{n} s is the longest clip at this film's size. Extend adds a shot that carries on from this one.", n: cap })}
          </p>
        ) : null}
        {suggestion ? (
          <div className="flow-suggestion" role="group" aria-label={t("flow.shots.suggests", { defaultValue: "The writer suggests" })}>
            <span className="flow-shot__eyebrow">{t("flow.shots.suggests", { defaultValue: "The writer suggests" })}</span>
            {suggestion.shot.title && suggestion.shot.title !== shot.title ? <strong>{suggestion.shot.title}</strong> : null}
            <p>{suggestion.shot.stillPrompt}</p>
            {suggestion.shot.motionPrompt ? <p className="muted-text">{suggestion.shot.motionPrompt}</p> : null}
            <div className="flow-shots__actions">
              <button type="button" className="primary-button small-button" disabled={story.busy} onClick={() => void applySuggestion()}>
                {t("flow.shots.useThis", { defaultValue: "Use this" })}
              </button>
              <button type="button" className="secondary-button small-button" onClick={() => setSuggestion(null)}>
                {t("flow.shots.keepMine", { defaultValue: "Keep mine" })}
              </button>
            </div>
          </div>
        ) : null}
        {problem ? <p className="callout error" role="alert">{problem}</p> : null}
        <div className="flow-shot__tools">
          <button type="button" className={`flow-writer-button${writing ? " is-writing" : ""}`} disabled={writing || locked || hold !== null || noWriter !== null}
            title={hold ?? noWriter ?? undefined} aria-describedby={rewriteWhy ? whyId : undefined} onClick={() => void rewrite()}>
            <PenIcon />
            {writing ? t("flow.shots.writing", { defaultValue: "Writing…" }) : t("flow.shots.rewrite", { defaultValue: "Rewrite" })}
          </button>
          <OffReason id={whyId} text={rewriteWhy} />
          <button type="button" className="secondary-button small-button" disabled={story.busy}
            onClick={() => void story.op("extend_shot", { shotId: shot.id })}>
            <ExtendIcon />
            {t("flow.shots.extend", { defaultValue: "Extend" })}
          </button>
          <span className="flow-shot__spacer" />
          <button type="button" data-pair="move" className="icon-button" disabled={index === 0}
            aria-label={t("flow.shots.up", { defaultValue: "Move shot {n} up", n: number })} title={t("flow.shots.upShort", { defaultValue: "Move up" })}
            onClick={() => void story.op("reorder", { order: movedOrder(ids, shot.id, -1) })}>
            <ChevronUpIcon width={14} height={14} />
          </button>
          <button type="button" data-pair="move" className="icon-button" disabled={index === ids.length - 1}
            aria-label={t("flow.shots.down", { defaultValue: "Move shot {n} down", n: number })} title={t("flow.shots.downShort", { defaultValue: "Move down" })}
            onClick={() => void story.op("reorder", { order: movedOrder(ids, shot.id, 1) })}>
            <ChevronDownIcon width={14} height={14} />
          </button>
          <button type="button" className="icon-button" disabled={locked}
            aria-label={t("flow.shots.remove", { defaultValue: "Remove shot {n}", n: number })} title={t("flow.shots.removeShort", { defaultValue: "Remove" })}
            onClick={() => void story.op("remove_shot", { shotId: shot.id })}>
            <CloseIcon width={14} height={14} />
          </button>
        </div>
      </div>
    </li>
  );
}
