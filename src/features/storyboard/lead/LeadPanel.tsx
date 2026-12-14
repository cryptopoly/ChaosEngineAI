/**
 * The lead column of the Overview (D0230): the setup before Start, then one conversation with the project lead.
 * The lead's words, its plan cards and job cards show; the app's own steps are thin dividers; reading and
 * bookkeeping calls fold into one closed line. The reply box sends to the same thread from here and from the small
 * card on Plan and the Board.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { proposeStoryboardPlan } from "../../../api/storyboardPlan";
import type { LeadGrant, LeadReady } from "../../../api/storyboardLead";
import { RichMarkdown } from "../../../components/RichMarkdown";
import type { ChatMessage, StoryboardProject } from "../../../types";
import { DetachedTurnBubble, ToolCallList } from "../../chat/DetachedTurnBubble";
import { clampHours } from "../../chat/keepGoing";
import { StudioPlanCard } from "../../chat/StudioPlanCard";
import { plannedShotFromProposal } from "../castLock";
import { planOf } from "../planLogic";
import { PlanProposal } from "../PlanProposal";
import type { PlanChatDeps } from "../PlanTab";
import type { ProjectAppTab } from "../ProjectShell";
import { failureOf, useElapsed } from "../usePlan";
import type { UseStoryboardResult } from "../useStoryboard";
import { leadStarted, setupShown } from "./leadGate";
import { LeadPaused } from "./LeadPaused";
import type { LeadPause } from "./leadPause";
import { LeadSetup } from "./LeadSetup";
import { LeadWorkChoice, LeadWorkLine, pickFor, rememberPick, type LeadWorkPick } from "./LeadWork";
import { QUIET_TOOLS, leadRows, type LeadStatus } from "./leadStatus";
import { afterSend, type UseLeadResult } from "./useLead";
import "./lead.css";

export interface LeadPanelProps {
  project: StoryboardProject;
  story: UseStoryboardResult;
  lead: UseLeadResult;
  status: LeadStatus;
  ready: LeadReady | null;
  /** Why the lead is paused, and what solves it; null while it is not. */
  pause: LeadPause | null;
  /** The pause's own fixes: a size that fits, and the chat model loaded again. */
  onUseSize: (resolution: string) => void;
  onReload: () => void;
  chat: PlanChatDeps;
  onOpenAppTab?: (tab: ProjectAppTab) => void;
  /** The owner chose to work by hand; "Work by hand instead" goes to where a shot is added by hand. */
  byHand: boolean;
  onByHand: () => void;
  /** The shot list is being written. Kept by the project's shell, so the line under the tabs says it too and a look
   *  at another tab does not lose it. */
  writing: boolean;
  onWriting: (writing: boolean) => void;
}

function LeadReply({ message, question }: { message: ChatMessage; question: boolean }) {
  const { t } = useTranslation("studio");
  const calls = message.toolCalls ?? [];
  // Reading and bookkeeping calls fold into one closed line, refused ones too: their text is written for the model.
  const quiet = calls.filter((call) => QUIET_TOOLS.has(call.name));
  const shown = calls.filter((call) => !quiet.includes(call));
  return (
    <li className={`lead-thread__row lead-thread__row--lead${question ? " lead-thread__row--question" : ""}`}>
      {question ? <span className="eyebrow lead-thread__needs">{t("lead.thread.needsYou", { defaultValue: "The lead needs you" })}</span> : null}
      {message.text.trim() ? <div className="markdown-content"><RichMarkdown>{message.text}</RichMarkdown></div> : null}
      {message.studioPlans?.length ? (
        <div className="studio-plan-stack">
          {message.studioPlans.map((plan) => <StudioPlanCard key={plan.planId} plan={plan} />)}
        </div>
      ) : null}
      {shown.length ? <ToolCallList calls={shown} /> : null}
      {quiet.length ? (
        <details className="lead-thread__steps">
          <summary>{t("lead.thread.steps", { defaultValue: "{n, plural, one {# step} other {# steps}} · Details", n: quiet.length })}</summary>
          <ToolCallList calls={quiet} />
        </details>
      ) : null}
    </li>
  );
}

export function LeadPanel({ project, story, lead, status, ready, pause, onUseSize, onReload, chat, onOpenAppTab, byHand, onByHand, writing, onWriting: setWriting }: LeadPanelProps) {
  const { t } = useTranslation("studio");
  const [text, setText] = useState("");
  // How the lead works is chosen before every new run: nothing is picked until the owner picks.
  const [pick, setPickState] = useState<LeadWorkPick>(() => pickFor(project.id));
  const setPick = (next: LeadWorkPick) => { rememberPick(project.id, next); setPickState(next); };
  const [needPick, setNeedPick] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const elapsed = useElapsed(writing);
  const end = useRef<HTMLLIElement>(null);
  const box = useRef<HTMLTextAreaElement>(null);
  const snapshot = lead.lead;
  const run = snapshot?.run ?? null;
  const plan = planOf(project);
  const started = lead.messages.length > 0 || leadStarted(snapshot);
  // The shot list is kept with the project until it is used or discarded, so another tab or a reload still has it.
  const proposalKey = JSON.stringify(project.proposal ?? null);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const proposal = useMemo(() => project.proposal ?? null, [proposalKey]);
  // The app's own steps are written for the model: they are not part of what the owner reads.
  const rows = leadRows(lead.messages, status.state === "question").filter((row) => row.kind !== "step");
  const rowCount = rows.length;
  const partial = snapshot?.turn.partial?.text.length ?? 0;

  useEffect(() => {
    end.current?.scrollIntoView?.({ block: "nearest" });
  }, [rowCount, partial, status.state]);
  // A question, and a plan the owner declined (its buttons are gone, and the next thing is to say what to change).
  const declined = pause?.kind === "declined";
  useEffect(() => {
    if (status.state === "question" || declined) box.current?.focus();
  }, [status.state, declined]);
  // Arriving from Start on the list leaves focus on the page: put it on the lead, so Tab goes on from here.
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    if (!document.activeElement || document.activeElement === document.body) heading.current?.focus({ preventScroll: true });
  }, []);

  async function writeShots() {
    setWriting(true);
    setProblem(null);
    try {
      const next = await proposeStoryboardPlan(project.id, { brief: plan.brief, filmSeconds: plan.filmSeconds, shots: null });
      await story.op("keep_proposal", { proposal: { shots: next.shots.map((shot) => plannedShotFromProposal(shot, project)), note: next.note, model: next.model, seconds: next.seconds, sawPictures: next.sawPictures } });
    } catch (err) {
      setProblem(failureOf(err).message);
    } finally {
      setWriting(false);
    }
  }

  /** The run starts, or carries on, the way the owner chose; the next new run asks again. */
  async function begin(mode: LeadGrant, hours: number) {
    if (await lead.start(mode, clampHours(hours))) {
      rememberPick(project.id, null);
      setPickState(pickFor(project.id));
    }
  }

  /** Start: a film with a brief and no shots gets its shot list first, from the same planner as the Plan tab. */
  function start() {
    if (pick.mode === null) return setNeedPick(true);
    if (project.shots.length === 0 && plan.brief.trim() && !proposal) void writeShots();
    else void begin(pick.mode, pick.hours);
  }

  async function useShots() {
    if (!proposal) return;
    if (pick.mode === null) return setNeedPick(true);
    const ok = await story.op("apply_plan", { mode: "replace", shots: proposal.shots.map((shot) => plannedShotFromProposal(shot, project)) });
    if (!ok) return;
    void begin(pick.mode, pick.hours);
  }

  async function send() {
    const message = text.trim();
    if (!message || lead.busy) return;
    if (await lead.send(message)) setText((now) => afterSend(now, text));
  }

  const resting = status.state === "rendering" && status.resting;
  const suggested = ready?.stepsAside === true;
  const active = run?.state === "running" || run?.state === "waiting";
  // While the lead works, what the run was given. While it is paused, what Carry on will use: what was chosen
  // since, else how the run worked before it stopped. Null when that is not known (the app was closed since, and
  // the choice never survives that): Carry on then asks first.
  const granted: LeadGrant = run?.grant?.mode === "auto" && (run.grant.secondsLeft ?? 1) > 0 ? "auto" : "manual";
  const before = active ? null : run?.lastGrant ?? null;
  const work: LeadGrant | null = active ? granted : pick.mode ?? before?.mode ?? null;
  const hours = pick.mode === null && before?.hours ? before.hours : pick.hours;
  const mustAsk = !active && !before;
  const header = (workLine: boolean) => (
    <header className="lead-panel__header">
      <h3 ref={heading} tabIndex={-1}>{t("lead.title", { defaultValue: "Project lead" })}</h3>
      {chat.loadedChatModel ? <span className="muted-text">{chat.loadedChatModel}</span> : null}
      {workLine && run && work && !mustAsk && status.state !== "finished" && status.state !== "idle" ? (
        <LeadWorkLine mode={work} secondsLeft={active && work === "auto" ? run.grant?.secondsLeft ?? null : null}
          hours={hours} suggested={suggested} busy={lead.busy}
          onApply={(mode, h) => (active ? void lead.grant(mode, h) : setPick({ mode, hours: h }))} />
      ) : null}
    </header>
  );
  const choice = (
    <>
      <LeadWorkChoice value={pick.mode} hours={pick.hours} suggested={suggested} busy={lead.busy || story.busy} name="lead-work-shots"
        onChange={(mode) => { setNeedPick(false); setPick({ ...pick, mode }); }} onHours={(hours) => setPick({ ...pick, hours })} />
      {needPick && pick.mode === null ? (
        <p className="lead-setup__why" role="alert">{t("lead.work.chooseFirst", { defaultValue: "Choose how the lead should work." })}</p>
      ) : null}
    </>
  );

  if (setupShown(lead.lead, status, lead.messages.length)) {
    return (
      <section className="lead-panel" aria-label={t("lead.title", { defaultValue: "Project lead" })}>
        {header(false)}
        {writing ? (
          <p className="lead-panel__writing" role="status">
            {t("lead.shots.writing", { defaultValue: "Writing the shots… {seconds} s", seconds: elapsed })}
          </p>
        ) : proposal ? (
          <div className="lead-panel__shots">
            <p>{t("lead.shots.intro", { defaultValue: "Here is a shot list for your brief. The lead works from these shots." })}</p>
            {/* Answered on the setup screen a moment ago: said in one line, not asked again. */}
            {pick.mode ? (
              <LeadWorkLine mode={pick.mode} secondsLeft={null} hours={pick.hours} suggested={suggested} busy={lead.busy || story.busy}
                onApply={(mode, h) => setPick({ mode, hours: h })} />
            ) : choice}
            <PlanProposal proposal={proposal} project={project} target={plan.filmSeconds} busy={story.busy || lead.busy}
              onUse={() => void useShots()} onAgain={() => void writeShots()} onDiscard={() => void story.op("drop_proposal", {})} />
          </div>
        ) : (
          <>
            {byHand ? (
              <p className="muted-text">
                {t("lead.idle", { defaultValue: "The lead is idle. Start it whenever you like; it picks up from the film as it is." })}
              </p>
            ) : null}
            <LeadSetup project={project} ready={ready} chat={chat} busy={lead.busy || story.busy} again={false}
              work={pick.mode} hours={pick.hours} onWork={(mode) => setPick({ ...pick, mode })} onHours={(hours) => setPick({ ...pick, hours })}
              onStart={start}
              onByHand={onByHand}
              onOpenAppTab={onOpenAppTab}
              onUseSize={onUseSize}
              onUseImageModel={(id) => void story.op("edit_project", { defaults: { imageModel: id, finalImageModel: id } })}
              onUseVideoModel={(id) => void story.op("edit_project", { defaults: { videoModel: id } })}
              onSaveBrief={(brief) => story.op("set_plan", { brief })} />
          </>
        )}
        {problem ? (
          <div className="callout error" role="alert">
            <p>{problem}</p>
            <button type="button" className="secondary-button" disabled={pick.mode === null}
              onClick={() => { setProblem(null); if (pick.mode) void begin(pick.mode, pick.hours); }}>
              {t("lead.shots.without", { defaultValue: "Start without a shot list" })}
            </button>
          </div>
        ) : null}
        {lead.error ? <p className="callout error" role="alert">{lead.error}</p> : null}
      </section>
    );
  }

  return (
    <section className="lead-panel" aria-label={t("lead.title", { defaultValue: "Project lead" })}>
      {header(true)}
      <ol className="lead-thread" aria-live="polite">
        {rows.map((row) =>
          row.kind === "lead" ? (
            <LeadReply key={row.index} message={row.message} question={row.question} />
          ) : (
            <li key={row.index} className="lead-thread__row lead-thread__row--owner">
              <span className="eyebrow">{t("lead.thread.you", { defaultValue: "You" })}</span>
              <p className="message-text">{row.message.text}</p>
            </li>
          ),
        )}
        {snapshot?.kept?.map((message, index) => (
          <li key={`kept-${index}`} className="lead-thread__row lead-thread__row--owner">
            <span className="eyebrow">{t("lead.thread.you", { defaultValue: "You" })}</span>
            <p className="message-text">{message.text}</p>
          </li>
        ))}
        {snapshot?.turn.running ? (
          <li className="lead-thread__row lead-thread__row--lead">
            {snapshot.turn.plans.length ? (
              <div className="studio-plan-stack">
                {snapshot.turn.plans.map((p) => (
                  <StudioPlanCard key={p.planId} plan={p} lead={{ onCarryOn: (h) => lead.grant("auto", h) }} />
                ))}
              </div>
            ) : (
              <DetachedTurnBubble plain sessionId={snapshot.sessionId}
                turn={{ sessionId: snapshot.sessionId, plans: [], ...(snapshot.turn.partial ? { partial: snapshot.turn.partial } : {}) }} />
            )}
          </li>
        ) : null}
        <li ref={end} aria-hidden="true" />
      </ol>

      {status.state === "finished" && snapshot?.notes.length ? (
        <section className="lead-panel__notes" aria-labelledby="lead-notes-title">
          <h4 id="lead-notes-title" className="eyebrow">{t("lead.notes.title", { defaultValue: "Notes" })}</h4>
          <ul>
            {snapshot.notes.map((note, index) => (
              <li key={index}>
                {note.code === "no-music"
                  ? t("lead.notes.noMusic", { defaultValue: "The film has no music: nothing on this computer can make it yet. Get a music model and its pack in Music, then ask the lead to add music." })
                  : note.code === "cast-words"
                  ? t("lead.notes.castWords", {
                      defaultValue: "{n, plural, one {# picture was} other {# pictures were}} made without the cast picture: the pictures model cannot use one.",
                      n: Number(note.shots ?? 0),
                    })
                  : note.code === "tries"
                    ? t("lead.notes.tries", { defaultValue: "Shot {shot} took {tries} tries.", shot: note.shot, tries: note.tries })
                    : t("lead.notes.failed", {
                        defaultValue: "{n, plural, one {Shot {list} failed} other {Shots {list} failed}} and still {n, plural, one {needs} other {need}} a look.",
                        n: Array.isArray(note.shots) ? note.shots.length : 1,
                        list: Array.isArray(note.shots) ? note.shots.join(", ") : "",
                      })}
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      {(status.state === "paused" || status.state === "blocked") && pause ? (
        <LeadPaused pause={pause} facts={{ size: project.defaults.resolution, minutes: run?.stallMinutes }} busy={lead.busy || story.busy}
          work={work} hours={hours} onUseSize={onUseSize} onReload={onReload}
          ask={mustAsk ? (
            <LeadWorkChoice value={pick.mode} hours={pick.hours} suggested={suggested} busy={lead.busy || story.busy} name="lead-work-carry"
              onChange={(mode) => setPick({ ...pick, mode })} onHours={(h) => setPick({ ...pick, hours: h })} />
          ) : null}
          onCarryOn={(grant, h) => void begin(grant, h)} onFresh={() => void lead.fresh()} />
      ) : null}

      {lead.error ? <p className="callout error" role="alert">{lead.error}</p> : null}
      <form className="lead-panel__reply" onSubmit={(event) => { event.preventDefault(); void send(); }}>
        <label className="sr-only" htmlFor="lead-reply">{t("lead.reply.label", { defaultValue: "Message to the lead" })}</label>
        <textarea id="lead-reply" ref={box} rows={2} className="text-area" value={text}
          placeholder={resting
            ? t("lead.reply.resting", { defaultValue: "The lead is resting while this renders. It reads your message when it is back." })
            : status.state === "question"
              ? t("lead.reply.answer", { defaultValue: "Answer the lead…" })
              : status.state === "finished"
                ? t("lead.reply.change", { defaultValue: "Ask for a change…" })
                : t("lead.reply.placeholder", { defaultValue: "Tell the lead what to do or change…" })}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              void send();
            }
          }} />
        <button type="submit" className="primary-button lead-panel__send" disabled={lead.busy || !text.trim()}
          title={t("lead.reply.send", { defaultValue: "Send to the lead" })}>
          {t("lead.reply.sendShort", { defaultValue: "Send" })}
        </button>
      </form>
      {status.active && !resting ? (
        <p className="muted-text lead-panel__hint">
          {t("lead.reply.pauses", { defaultValue: "A message pauses the lead after this step. Carry on hands the film back." })}
        </p>
      ) : null}
    </section>
  );
}
