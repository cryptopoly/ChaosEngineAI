/**
 * The Plan tab of a project (S8, film from an idea): a brief and style pictures, shots the loaded chat model
 * proposes, each shot editable in place with its own "Rework with the model" chat, and a direction chat for
 * the whole film. Everything the model writes is a proposal until the user applies it, and every applied
 * change is an ordinary op, so Undo, Redo and the revision check hold. The Storyboard tab makes the pictures and
 * clips; once shots have takes, each row shows its picture, and "Variations for every shot…" asks for more pictures
 * or clips of every shot at once (the only thing this tab starts, off while the lead holds the project).
 *
 * A tab of its own (not a panel on the Storyboard tab) because planning is a step before the board, it needs
 * room for two conversations, and the board's shot cards stay as they are.
 */
import { useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { fillStoryboardPlan, proposeStoryboardPlan } from "../../api/storyboardPlan";
import type { ImageOutputArtifact, StoryboardProject } from "../../types";
import { plannedShotFromProposal } from "./castLock";
import { PlanBrief } from "./PlanBrief";
import { planOf, stylesOf } from "./planLogic";
import { PlanModelBar, type ChatModelChoice } from "./PlanModelBar";
import { PlanProposal } from "./PlanProposal";
import { PlanShotList } from "./PlanShotList";
import { SongPanel } from "./song/SongPanel";
import type { ProjectTabId } from "./projectRoute";
import { failureOf, useElapsed, usePlanStatus } from "./usePlan";
import type { UseStoryboardResult } from "./useStoryboard";
import { useLeadHold } from "./lead/LeadHold";
import { MoreVariationsDialog } from "./variations";
import "./plan.css";

/** What the Plan tab needs from the app to offer loading a chat model. */
export interface PlanChatDeps {
  /** Installed chat models the user can load from here. */
  chatModels?: ChatModelChoice[];
  preferredChatModel?: string | null;
  /** The loaded chat model's name, from the workspace (changes when a load finishes). */
  loadedChatModel?: string | null;
  /** Whether the loaded chat model calls tools (null: unknown) and its context window: the lead's ready check. */
  loadedSupportsTools?: boolean | null;
  loadedContextTokens?: number | null;
  onLoadChatModel?: (key: string) => Promise<void>;
}

export interface PlanTabProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  imageGallery: ImageOutputArtifact[];
  chat: PlanChatDeps;
  onTab: (tab: ProjectTabId) => void;
  /** Open a shot in the shot editor (a lip-sync coverage row's Lengthen or Shorten); without it the Storyboard opens. */
  onOpenShot?: (shotId: string, field?: "length") => void;
  /** The small Project lead card (D0230): one conversation per film, so Plan has no chat of its own. */
  leadCard?: React.ReactNode;
}

export function PlanTab({ story, project, imageGallery, chat, onTab, onOpenShot, leadCard }: PlanTabProps) {
  const { t } = useTranslation("studio");
  const plan = planOf(project);
  const styleKey = stylesOf(project).map((r) => `${r.id}:${r.images.length}:${(r.palette ?? []).join("")}:${r.description.length}`).join("|");
  const statusKey = `${chat.loadedChatModel ?? ""}|${project.defaults.imageModel ?? ""}|${project.brand?.styleUse ?? ""}|${styleKey}`;
  const { status, reload } = usePlanStatus(project.id, statusKey);
  // The proposed shots are kept with the project until they are used or discarded: the list the lead wrote on
  // Overview is the one shown here, and one proposed here is still there after a look at another tab.
  const proposalKey = JSON.stringify(project.proposal ?? null);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const proposal = useMemo(() => project.proposal ?? null, [proposalKey]);
  const [proposing, setProposing] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [moreAll, setMoreAll] = useState(false);
  const hold = useLeadHold();
  const elapsed = useElapsed(proposing);
  const modelBar = useRef<HTMLDivElement>(null);
  const toBoard = useRef<HTMLButtonElement>(null);
  const lastAsk = useRef<{ brief: string; filmSeconds: number | null; shots: number | null } | null>(null);
  const chatModel = status?.chatModel ?? null;
  const canAsk = Boolean(chatModel);

  async function propose(brief: string, filmSeconds: number | null, shots: number | null) {
    lastAsk.current = { brief, filmSeconds, shots };
    setProposing(true);
    setProblem(null);
    try {
      const next = await proposeStoryboardPlan(project.id, { brief, filmSeconds, shots });
      await story.op("keep_proposal", { proposal: { shots: next.shots.map((shot) => plannedShotFromProposal(shot, project)), note: next.note, model: next.model, seconds: next.seconds, sawPictures: next.sawPictures, shotCap: next.shotCap ?? null, capReason: next.capReason ?? null } });
    } catch (err) {
      const failure = failureOf(err);
      if (failure.code === "no-model") void reload();
      setProblem(failure.message);
    } finally {
      setProposing(false);
    }
  }

  async function fillUp() {
    if (!proposal) return;
    setProposing(true);
    setProblem(null);
    try {
      const next = await fillStoryboardPlan(project.id, proposal.shots, plan.filmSeconds);
      await story.op("keep_proposal", { proposal: { ...proposal, shots: next.shots.map((shot) => plannedShotFromProposal(shot, project)), shotCap: next.shotCap, capReason: next.capReason } });
    } catch (err) {
      const failure = failureOf(err);
      if (failure.code === "no-model") void reload();
      setProblem(failure.message);
    } finally {
      setProposing(false);
    }
  }

  async function use(mode: "append" | "replace") {
    if (!proposal) return;
    const ok = await story.op("apply_plan", {
      mode,
      shots: proposal.shots.map((shot) => plannedShotFromProposal(shot, project)),
    });
    // Applying the shots drops the kept list. Its buttons are gone: land on the next step instead of the page.
    if (ok) requestAnimationFrame(() => toBoard.current?.focus());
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

  const showModelMissing = () => {
    void reload();
    modelBar.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  };

  const style = status?.style;
  const styleLine =
    style?.mode === "pictures"
      ? t("board.style.modePictures", { defaultValue: "The style goes in as pictures: {model} takes {n, plural, one {# reference picture} other {# reference pictures}}.", model: style.stillModel ?? "", n: style.pictureSlots })
      : style?.mode === "words"
        ? project.brand?.styleUse === "words"
          ? t("board.style.modeWordsChosen", { defaultValue: "The style goes into each prompt as words, as set in Cast." })
          : t("board.style.modeWords", { defaultValue: "The style goes into each prompt as words: {model} cannot take reference pictures.", model: style.stillModel ?? t("board.style.thisModel", { defaultValue: "this still model" }) })
        : null;

  return (
    <div className="plan-tab">
      <div className="plan-tab__main">
        <div ref={modelBar}>
          <PlanModelBar
            chatModel={chatModel}
            known={status !== null}
            choices={chat.chatModels ?? []}
            preferredKey={chat.preferredChatModel}
            loading={loading}
            onLoad={chat.onLoadChatModel ? (key) => void load(key) : undefined}
          />
        </div>

        <PlanBrief
          story={story}
          project={project}
          imageGallery={imageGallery}
          canPropose={canAsk}
          proposing={proposing}
          elapsed={elapsed}
          modelName={chatModel?.name ?? null}
          hasProposal={proposal != null || project.shots.length > 0}
          onPropose={(brief, filmSeconds, shots) => void propose(brief, filmSeconds, shots)}
          onOpenCast={() => onTab("cast")}
        />

        {problem ? (
          <div className="callout error" role="alert">
            <p>{problem}</p>
          </div>
        ) : null}

        <SongPanel story={story} project={project} onOpenShot={onOpenShot ?? (() => onTab("storyboard"))} />

        {proposal ? (
          <PlanProposal
            proposal={proposal}
            project={project}
            target={plan.filmSeconds}
            busy={story.busy || proposing}
            onUse={(mode) => void use(mode)}
            onAgain={() => {
              // A list written on Overview was asked for with the saved brief and length.
              const ask = lastAsk.current ?? { brief: plan.brief, filmSeconds: plan.filmSeconds, shots: null };
              void propose(ask.brief, ask.filmSeconds, ask.shots);
            }}
            onDiscard={() => void story.op("drop_proposal", {})}
            onFill={() => void fillUp()}
          />
        ) : null}

        <section className="plan-shots" aria-labelledby="plan-shots-title">
          <div className="plan-section-head plan-shots__head">
            <div>
              <h3 id="plan-shots-title">{t("board.plan.shots.title", { defaultValue: "Shots" })}</h3>
              {styleLine ? <p className="muted-text plan-shots__style" title={style?.words || undefined}>{styleLine}</p> : null}
            </div>
            {project.shots.length > 0 ? (
              <div className="plan-shots__head-actions">
                {project.shots.some((shot) => shot.takes.length > 0) ? (
                  <button type="button" className="secondary-button" disabled={hold !== null} title={hold ?? undefined} onClick={() => setMoreAll(true)}>
                    {t("board.plan.shots.variationsAll", { defaultValue: "Variations for every shot…" })}
                  </button>
                ) : null}
                <button type="button" className="primary-button" ref={toBoard} onClick={() => onTab("storyboard")}>
                  {t("board.plan.shots.toBoard", { defaultValue: "Make them on Drafts" })}
                </button>
              </div>
            ) : null}
          </div>
          {project.shots.length === 0 ? (
            <p className="plan-shots__empty muted-text">
              {t("board.plan.shots.empty", { defaultValue: "No shots yet. Write a brief and propose shots, or add them one by one on the Drafts tab." })}
            </p>
          ) : (
            <PlanShotList story={story} project={project} canAsk={canAsk} onModelMissing={showModelMissing} />
          )}
          {moreAll ? <MoreVariationsDialog project={project} shotIds={[]} story={story} onClose={() => setMoreAll(false)} /> : null}
        </section>
      </div>

      <aside className="plan-tab__aside">
        {leadCard}
      </aside>
    </div>
  );
}
