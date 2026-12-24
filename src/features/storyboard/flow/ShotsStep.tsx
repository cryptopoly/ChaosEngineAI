/**
 * Step 4, Shots (WP4): the shot list, edited in place. Each shot has a title, "What we see", "What moves", a length and
 * the cast in it; Add, Extend, move and remove are ordinary ops (Undo works). The length card shows the total against
 * the film's length with "Spread N s over the shots". The writer (the loaded chat model) writes only when asked:
 * "Suggest shots" lands its shots as the film's shots (one Undo takes them away), "Redo all shots" writes them again,
 * and each shot's "Rewrite" is offered as Use this / Keep mine. A film cut to a song keeps its Song section here. The
 * shot list checks (B1488) read the shots before anything renders: a count above the list, the notes on each shot.
 */
import { useEffect, useId, useRef, useState, type CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import { proposeStoryboardPlan } from "../../../api/storyboardPlan";
import { useReducedMotion } from "../../../hooks/useReducedMotion";
import type { StoryboardProject } from "../../../types";
import { plannedShotFromProposal } from "../castLock";
import { ConfirmDialog } from "../ConfirmDialog";
import { useLeadHold } from "../lead/LeadHold";
import { filmLength, lengthsDiffer, shotMadeSeconds } from "../filmLength";
import { OffReason } from "../OffReason";
import { PlanModelBar } from "../PlanModelBar";
import { planOf } from "../planLogic";
import { isMusicVideo, useIsMusicVideoList } from "../projectRoute";
import { SongPanel } from "../song/SongPanel";
import { failureOf, usePlanStatus } from "../usePlan";
import { madeCounts } from "./pictures/makingLogic";
import { notesByShot } from "./shots/checksLogic";
import { LengthCard } from "./shots/LengthCard";
import { ShotRow } from "./shots/ShotRow";
import { PenIcon, WarnIcon } from "./shots/ShotsIcons";
import { filmTotal, shotCapOf } from "./shots/shotsLogic";
import { nameList, uncastNames, uncastShotIds } from "./shots/uncastLogic";
import { useShotChecks } from "./shots/useShotChecks";
import type { FlowStepProps } from "./stepProps";
import "../plan.css";
import "./style/flowRefs.css";
import "./shots/shots.css";

/** What the last Suggest or Redo landed, while it is still the project's newest change (its Undo takes it away). */
interface Landed {
  count: number;
  total: number;
  redo: boolean;
  revision: number | null;
}

type WriterT = (key: string, options: { defaultValue: string }) => string;

/** Why the writer's buttons are off: no chat model loaded (or none installed); null while unknown or loaded. */
export function writerMissing(known: boolean, loaded: boolean, installed: boolean, t: WriterT): string | null {
  if (!known || loaded) return null;
  return installed
    ? t("flow.shots.noWriterLoaded", { defaultValue: "No chat model is loaded. Load one at the top of this step and the writer can write." })
    : t("flow.shots.noWriterInstalled", { defaultValue: "No chat model is installed. Get one under Chat > Models and the writer can write." });
}

function songShown(project: StoryboardProject, guide: FlowStepProps["guide"]): boolean {
  if (project.song || isMusicVideo(project.id)) return true;
  return Boolean(guide?.stages.stages.some((stage) => (stage.id === "song" || stage.id === "lipsync") && stage.applies));
}

export function ShotsStep({ story, project, timeline, guide, deps, onTab, onOpenShot, focus }: FlowStepProps) {
  const { t, i18n } = useTranslation("studio");
  const chat = deps.chat ?? {};
  const plan = planOf(project);
  const d = project.defaults;
  const statusKey = `${chat.loadedChatModel ?? ""}|${d.width}x${d.height}|${d.fps}|${d.videoModel ?? ""}`;
  const { status, reload } = usePlanStatus(project.id, statusKey);
  const hold = useLeadHold();
  const chatModel = status?.chatModel ?? null;
  // With no chat model loaded the writer's buttons are off and say why (the bar at the top offers a load); before
  // the status arrives they ask anyway, and the backend says when none is loaded.
  const noWriter = writerMissing(status !== null, chatModel !== null, (chat.chatModels ?? []).length > 0, t);
  const canAsk = noWriter === null && hold === null;
  const cap = shotCapOf(status?.shotCap);
  const songList = useIsMusicVideoList();
  const withSong = songList || songShown(project, guide);
  const target = project.song ? null : plan.filmSeconds;
  const [writing, setWriting] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [landed, setLanded] = useState<Landed | null>(null);
  // ST-8: new shots in place of these take what was made for them out of the film, so that is asked first.
  const [asking, setAsking] = useState<"redo" | "kept" | null>(null);
  const modelBar = useRef<HTMLDivElement>(null);
  const checks = useShotChecks(project.id, project.revision, project.shots.length > 0);
  const checksAt = notesByShot(checks);
  const list = useRef<HTMLOListElement>(null);

  // The Undo offered under a Suggest or Redo stays only while that change is the newest one.
  useEffect(() => {
    if (!landed) return;
    if (landed.revision === null) setLanded({ ...landed, revision: project.revision });
    else if (landed.revision !== project.revision) setLanded(null);
  }, [landed, project.revision]);

  // Another step asked for a shot: bring it into view.
  useEffect(() => {
    if (!focus.shotId) return;
    list.current?.querySelector<HTMLElement>(`[data-shot-id="${focus.shotId}"]`)?.scrollIntoView?.({ block: "nearest" });
    focus.onFocused();
  }, [focus]);

  // Pictures or Clips asked for a shot's words ("Edit the words", "Write the words"): the row, its first field focused.
  const wordsOf = focus.editRequest?.field === "words" ? focus.editRequest.shotId : null;
  useEffect(() => {
    if (!wordsOf) return;
    requestAnimationFrame(() => {
      const row = list.current?.querySelector<HTMLElement>(`[data-shot-id="${wordsOf}"]`);
      row?.scrollIntoView?.({ block: "center" });
      row?.querySelector<HTMLTextAreaElement>("textarea:not([disabled])")?.focus();
    });
    focus.onEditRequestHandled();
  }, [wordsOf]); // once per request: the callbacks are not dependencies

  const calm = useReducedMotion();
  const showModelMissing = () => {
    void reload();
    modelBar.current?.scrollIntoView?.({ block: "nearest", behavior: calm ? "auto" : "smooth" });
  };

  async function write(redo: boolean) {
    if (!canAsk) {
      showModelMissing();
      return;
    }
    setWriting(true);
    setProblem(null);
    try {
      const next = await proposeStoryboardPlan(project.id, { brief: plan.brief, filmSeconds: target });
      const shots = next.shots.map((shot) => plannedShotFromProposal(shot, project));
      if (await story.op("apply_plan", { mode: "replace", shots })) {
        setLanded({ count: shots.length, total: filmTotal(shots), redo, revision: null });
      }
    } catch (err) {
      const failure = failureOf(err);
      if (failure.code === "no-model") void reload();
      setProblem(failure.message);
    } finally {
      setWriting(false);
    }
  }

  async function useKept() {
    await story.op("apply_plan", { mode: "replace", shots: (project.proposal?.shots ?? []).map((shot) => plannedShotFromProposal(shot, project)) });
  }

  const made = madeCounts(project.shots);
  const replace = (what: "redo" | "kept") => {
    if (made.pictures + made.clips > 0) setAsking(what);
    else void (what === "redo" ? write(true) : useKept());
  };

  const uncast = uncastNames(project);

  async function addUncast() {
    const characters = uncast.slice(0, 12).map((u) => ({ name: u.name }));
    if (await story.op("add_characters", { characters, tickNamed: true })) onTab("cast");
  }

  async function load(key: string) {
    if (!chat.onLoadChatModel) return;
    setLoading(true);
    try {
      await chat.onLoadChatModel(key);
    } finally {
      setLoading(false);
      void reload();
    }
  }

  const noBrief = !plan.brief.trim();
  const length = filmLength(project, timeline);
  const kept = project.proposal ?? null;
  // Why the writer's buttons are off, said beside them in a few words (STUDIO-1); the tooltip keeps the sentence.
  const whyId = useId();
  const writerWhy = hold !== null
    ? t("flow.shots.whyLead", { defaultValue: "Do the rest is running" })
    : noWriter !== null
      ? t("flow.shots.whyWriter", { defaultValue: "Needs a chat model" })
      : noBrief
        ? t("flow.shots.whyBrief", { defaultValue: "Write the brief on Overview first" })
        : null;
  const writerButton = (label: string, redo: boolean, primary = false) => {
    const off = writing || noBrief || hold !== null || noWriter !== null || story.busy;
    // The empty state already says "Write a few words ... Go to Overview" for a missing brief.
    const why = writing || (primary && noBrief && hold === null && noWriter === null) ? null : writerWhy;
    const id = `${whyId}-${redo ? "redo" : "suggest"}`;
    return (
      <>
        {/* Off, the primary look would read as ready (STUDIO-19): a switched-off Suggest shots is a secondary button. */}
        <button type="button" data-starts-work="" className={primary && !writing && !off ? "primary-button" : primary && !writing ? "secondary-button" : `flow-writer-button${writing ? " is-writing" : ""}`}
          disabled={off}
          aria-describedby={why ? id : undefined}
          title={hold ?? noWriter ?? (noBrief ? t("flow.shots.needBrief", { defaultValue: "Write a few words about the film on Overview first." }) : undefined)}
          onClick={() => (redo ? replace("redo") : void write(false))}>
          <PenIcon />
          {writing ? t("flow.shots.writingShots", { defaultValue: "Writing the shots…" }) : label}
        </button>
        <OffReason id={id} text={why} />
      </>
    );
  };
  const addShot = (
    <button type="button" className="secondary-button small-button" disabled={story.busy} onClick={() => void story.op("add_shot", {})}>
      {t("flow.shots.add", { defaultValue: "Add a shot" })}
    </button>
  );

  return (
    <div className="flow-shots">
      <div className="flow-shots__main">
        <div ref={modelBar}>
          <PlanModelBar chatModel={chatModel} known={status !== null} choices={chat.chatModels ?? []} preferredKey={chat.preferredChatModel}
            loading={loading} onLoad={chat.onLoadChatModel ? (key) => void load(key) : undefined}
            onOpenChatModels={deps.onOpenAppTab ? () => deps.onOpenAppTab?.("chat-models") : undefined} />
        </div>

        {withSong ? <SongPanel story={story} project={project} onOpenShot={(shotId, field) => onOpenShot(shotId, field)} /> : null}

        {problem ? (
          <div className="callout error" role="alert">
            <p>{problem}</p>
          </div>
        ) : null}

        {kept && kept.shots.length > 0 ? (
          <div className="flow-shots__callout flow-shots__kept" role="status">
            <p>{t("flow.shots.kept", { defaultValue: "The writer wrote {n, plural, one {# shot} other {# shots}} for this film.", n: kept.shots.length })}</p>
            <div className="flow-shots__actions">
              <button type="button" className="primary-button small-button" disabled={story.busy}
                onClick={() => replace("kept")}>
                {t("flow.shots.keptUse", { defaultValue: "Use them" })}
              </button>
              <button type="button" className="secondary-button small-button" disabled={story.busy} onClick={() => void story.op("drop_proposal", {})}>
                {t("flow.shots.keptDrop", { defaultValue: "Discard" })}
              </button>
            </div>
          </div>
        ) : null}

        {landed ? (
          <div className="flow-shots__callout flow-shots__landed" role="status">
            <p>
              {landed.redo
                ? t("flow.shots.landedRedo", {
                    defaultValue: "New shots: {n, plural, one {# shot} other {# shots}}, {seconds} s. Change any of them; Undo brings the old ones back.",
                    n: landed.count,
                    seconds: landed.total,
                  })
                : t("flow.shots.landed", {
                    defaultValue: "The writer wrote {n, plural, one {# shot} other {# shots}}, {seconds} s. Change any of them; Undo takes them away.",
                    n: landed.count,
                    seconds: landed.total,
                  })}
            </p>
            <button type="button" className="secondary-button small-button" disabled={story.busy} onClick={() => void story.undo()}>
              {t("flow.shots.undo", { defaultValue: "Undo" })}
            </button>
          </div>
        ) : null}

        {project.shots.length === 0 ? (
          <div className="flow-shots__empty">
            <p>
              {target
                ? t("flow.shots.emptyLength", { defaultValue: "No shots yet. The writer can suggest them from the brief, the length ({seconds} s), the style and the cast. You can change every one.", seconds: target })
                : t("flow.shots.empty", { defaultValue: "No shots yet. The writer can suggest them from the brief, the style and the cast. You can change every one." })}
            </p>
            <div className="flow-shots__actions">
              {writerButton(t("flow.shots.suggest", { defaultValue: "Suggest shots" }), false, true)}
              <button type="button" className="secondary-button" disabled={story.busy} onClick={() => void story.op("add_shot", {})}>
                {t("flow.shots.addByHand", { defaultValue: "Add a shot by hand" })}
              </button>
            </div>
            {noBrief ? (
              <div className="flow-shots__actions">
                <span className="muted-text">{t("flow.shots.needBrief", { defaultValue: "Write a few words about the film on Overview first." })}</span>
                <button type="button" className="secondary-button small-button" onClick={() => onTab("overview")}>
                  {t("flow.shots.toOverview", { defaultValue: "Go to Overview" })}
                </button>
              </div>
            ) : null}
          </div>
        ) : (
          <>
            {uncast.length > 0 ? (
              // People the shots name who are not in the cast (design review M1): their faces would change from shot
              // to shot. Add makes them characters, ticked in the shots that name them, then opens Cast.
              <div className="flow-shots__callout flow-shots__callout--warn" role="note" data-uncast="">
                <WarnIcon />
                <p>
                  {t("flow.shots.uncast", {
                    defaultValue: "{names} {count, plural, one {is named in {n, plural, one {# shot} other {# shots}} and is not in the cast} other {are named in {n, plural, one {# shot} other {# shots}} and are not in the cast}}, so a face can change from shot to shot.",
                    names: nameList(uncast.map((u) => u.name), i18n.language),
                    count: uncast.length,
                    n: uncastShotIds(project, uncast).length,
                  })}
                </p>
                <button type="button" className="secondary-button small-button" disabled={story.busy || hold !== null} title={hold ?? undefined} onClick={() => void addUncast()}>
                  {t("flow.shots.uncastAdd", { defaultValue: "{count, plural, one {Add {names} to the cast} other {Add them to the cast}}", count: uncast.length, names: uncast[0]?.name ?? "" })}
                </button>
              </div>
            ) : null}
            {checks.length > 0 ? (
              <div className="flow-shots__callout flow-shots__callout--warn flow-shots__checks" role="note" data-checks="">
                <WarnIcon />
                <p>
                  {t("flow.checks.summary", {
                    defaultValue: "{n, plural, one {# thing} other {# things}} to look at before the pictures are made. Suggestions only: nothing is blocked.",
                    n: checks.length,
                  })}
                </p>
              </div>
            ) : null}
            <LengthCard story={story} shots={project.shots} target={target} cap={cap} made={lengthsDiffer(length) ? length.made : null}
              songFilm={project.song ? length.planned : null}
              actions={<>{writerButton(t("flow.shots.redo", { defaultValue: "Redo all shots" }), true)}{addShot}</>} />
            <ol className="flow-shots__list" ref={list}
              style={{ "--flow-shot-ratio": d.exportPreset.replace(":", " / ") } as CSSProperties}>
              {project.shots.map((shot, index) => (
                <ShotRow key={shot.id} story={story} project={project} shot={shot} number={index + 1} cap={cap}
                  canAsk={canAsk} hold={hold} noWriter={noWriter} onModelMissing={showModelMissing}
                  madeSeconds={shotMadeSeconds(timeline, shot.id, shot.seconds)}
                  notes={checksAt.get(shot.id)} />
              ))}
            </ol>
            <div className="flow-shots__actions">{addShot}</div>
          </>
        )}
        {asking ? (
          <ConfirmDialog
            title={asking === "redo"
              ? t("flow.shots.redoAsk", { defaultValue: "Write every shot again?" })
              : t("board.plan.proposal.confirmTitle", { defaultValue: "Replace the shots?" })}
            body={t("flow.shots.redoLoses", {
              defaultValue: "What was made for the shots you have leaves the film with them: {pictures, plural, =0 {no picture} one {# picture} other {# pictures}} and {clips, plural, =0 {no clip} one {# clip} other {# clips}}. Undo brings everything back.",
              ...made,
            })}
            confirmLabel={asking === "redo" ? t("flow.shots.redo", { defaultValue: "Redo all shots" }) : t("flow.shots.keptUse", { defaultValue: "Use them" })}
            onConfirm={() => {
              setAsking(null);
              void (asking === "redo" ? write(true) : useKept());
            }}
            onCancel={() => setAsking(null)}
          />
        ) : null}
      </div>
    </div>
  );
}
