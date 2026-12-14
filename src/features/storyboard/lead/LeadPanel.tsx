/**
 * The lead column of the Overview (D0230): the setup before Start, then one conversation with the project lead.
 * The lead's words, its plan cards and job cards show; the app's own steps are thin dividers; reading and
 * bookkeeping calls fold into one closed line. The reply box sends to the same thread from here and from the small
 * card on Plan and the Board.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { proposeStoryboardPlan } from "../../../api/storyboardPlan";
import type { LeadReady } from "../../../api/storyboardLead";
import { RichMarkdown } from "../../../components/RichMarkdown";
import type { ChatMessage, StoryboardProject } from "../../../types";
import { stopReason } from "../../chat/ChatKeepGoing";
import { DetachedTurnBubble, ToolCallList } from "../../chat/DetachedTurnBubble";
import { KEEP_GOING_DEFAULT_HOURS, KEEP_GOING_MAX_HOURS, clampHours, nudgeBody } from "../../chat/keepGoing";
import { StudioPlanCard } from "../../chat/StudioPlanCard";
import { plannedShotFromProposal } from "../castLock";
import { formatPatch } from "../formatLogic";
import { planOf } from "../planLogic";
import { PlanProposal } from "../PlanProposal";
import type { PlanChatDeps } from "../PlanTab";
import type { ProjectAppTab } from "../ProjectShell";
import type { ProjectTabId } from "../projectRoute";
import { failureOf, useElapsed } from "../usePlan";
import type { UseStoryboardResult } from "../useStoryboard";
import { leadStarted } from "./leadGate";
import { LeadSetup } from "./LeadSetup";
import { QUIET_TOOLS, leadRows, type LeadStatus } from "./leadStatus";
import type { UseLeadResult } from "./useLead";
import "./lead.css";

export interface LeadPanelProps {
  project: StoryboardProject;
  story: UseStoryboardResult;
  lead: UseLeadResult;
  status: LeadStatus;
  ready: LeadReady | null;
  chat: PlanChatDeps;
  onTab: (tab: ProjectTabId) => void;
  onOpenAppTab?: (tab: ProjectAppTab) => void;
}

function LeadReply({ message, question }: { message: ChatMessage; question: boolean }) {
  const { t } = useTranslation("studio");
  const calls = message.toolCalls ?? [];
  const quiet = calls.filter((call) => QUIET_TOOLS.has(call.name) && !/^Error:/.test(call.result ?? ""));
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

export function LeadPanel({ project, story, lead, status, ready, chat, onTab, onOpenAppTab }: LeadPanelProps) {
  const { t } = useTranslation("studio");
  const { t: tChat } = useTranslation("chat");
  const [text, setText] = useState("");
  const [hours, setHours] = useState(KEEP_GOING_DEFAULT_HOURS);
  const [writing, setWriting] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [byHand, setByHand] = useState(false);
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
  const rows = leadRows(lead.messages, status.state === "question");
  const rowCount = rows.length;
  const partial = snapshot?.turn.partial?.text.length ?? 0;

  useEffect(() => {
    end.current?.scrollIntoView?.({ block: "nearest" });
  }, [rowCount, partial, status.state]);
  useEffect(() => {
    if (status.state === "question") box.current?.focus();
  }, [status.state]);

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

  /** Start: a film with a brief and no shots gets its shot list first, from the same planner as the Plan tab. */
  function start() {
    if (project.shots.length === 0 && plan.brief.trim() && !proposal) void writeShots();
    else void lead.start("manual", hours);
  }

  async function useShots() {
    if (!proposal) return;
    const ok = await story.op("apply_plan", { mode: "replace", shots: proposal.shots.map((shot) => plannedShotFromProposal(shot, project)) });
    if (!ok) return;
    void lead.start("manual", hours);
  }

  async function send() {
    const message = text.trim();
    if (!message || lead.busy) return;
    if (await lead.send(message)) setText("");
  }

  const resting = status.state === "rendering" && status.resting;
  const canCarryOn = status.state === "paused";
  const header = (
    <header className="lead-panel__header">
      <h3>{t("lead.title", { defaultValue: "Project lead" })}</h3>
      {chat.loadedChatModel ? <span className="muted-text">{chat.loadedChatModel}</span> : null}
    </header>
  );

  if (!started || (status.state === "idle" && lead.messages.length === 0)) {
    return (
      <section className="lead-panel" aria-label={t("lead.title", { defaultValue: "Project lead" })}>
        {header}
        {writing ? (
          <p className="lead-panel__writing" role="status">
            {t("lead.shots.writing", { defaultValue: "Writing the shots… {seconds} s", seconds: elapsed })}
          </p>
        ) : proposal ? (
          <div className="lead-panel__shots">
            <p>{t("lead.shots.intro", { defaultValue: "Here is a shot list for your brief. The lead works from these shots." })}</p>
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
              onStart={start}
              onByHand={() => { setByHand(true); onTab("plan"); }}
              onOpenAppTab={onOpenAppTab}
              onUseSize={(resolution) => void story.op("edit_project", formatPatch(project.defaults, { resolution: resolution as never }))}
              onUseImageModel={(id) => void story.op("edit_project", { defaults: { imageModel: id, finalImageModel: id } })} />
          </>
        )}
        {problem ? (
          <div className="callout error" role="alert">
            <p>{problem}</p>
            <button type="button" className="secondary-button" onClick={() => { setProblem(null); void lead.start("manual", hours); }}>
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
      {header}
      <ol className="lead-thread" aria-live="polite">
        {rows.map((row) =>
          row.kind === "lead" ? (
            <LeadReply key={row.index} message={row.message} question={row.question} />
          ) : row.kind === "step" ? (
            <li key={row.index} className="lead-thread__row lead-thread__row--step">
              <details>
                <summary>
                  {t("lead.thread.carried", {
                    defaultValue: "Carried on ({n} of {cap})",
                    n: row.message.keepGoing?.nudge ?? "?",
                    cap: row.message.keepGoing?.cap ?? "?",
                  })}
                </summary>
                <p className="message-text">{nudgeBody(row.message.text)}</p>
              </details>
            </li>
          ) : (
            <li key={row.index} className="lead-thread__row lead-thread__row--owner">
              <span className="eyebrow">{t("lead.thread.you", { defaultValue: "You" })}</span>
              <p className="message-text">{row.message.text}</p>
            </li>
          ),
        )}
        {snapshot?.turn.running ? (
          <li className="lead-thread__row lead-thread__row--lead">
            {snapshot.turn.plans.length ? (
              <div className="studio-plan-stack">
                {snapshot.turn.plans.map((p) => (
                  <StudioPlanCard key={p.planId} plan={p} lead={{ onCarryOn: (h) => lead.grant("auto", h) }} />
                ))}
              </div>
            ) : (
              <DetachedTurnBubble sessionId={snapshot.sessionId}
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
                {note.code === "cast-words"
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

      {status.state === "paused" || status.state === "blocked" ? (
        <div className="lead-panel__paused" role="status">
          <p>
            {run?.stopCode === "app_restart"
              ? t("lead.paused.restart", { defaultValue: "The app closed while the lead was working. Everything made so far is saved." })
              : t("lead.paused.reason", { defaultValue: "The lead paused: {reason}", reason: run ? stopReason(tChat, run) : "" })}
          </p>
          {canCarryOn ? (
            <>
              <div className="lead-panel__carry">
                <button type="button" className="primary-button" disabled={lead.busy} onClick={() => void lead.start("manual", hours)}>
                  {t("lead.paused.carryStep", { defaultValue: "Carry on, I approve each step" })}
                </button>
                <button type="button" className="secondary-button" disabled={lead.busy} onClick={() => void lead.start("auto", clampHours(hours))}>
                  {t("lead.paused.carryAuto", { defaultValue: "Carry on without asking" })}
                </button>
              </div>
              <label className="lead-panel__hours">
                {t("lead.paused.hours", { defaultValue: "Without asking, for up to this many hours:" })}
                <input type="number" className="text-input" min={1} max={KEEP_GOING_MAX_HOURS} value={hours} onChange={(e) => setHours(Number(e.target.value))} />
              </label>
            </>
          ) : (
            <button type="button" className="primary-button" disabled={lead.busy} onClick={() => void lead.fresh()}>
              {t("lead.paused.fresh", { defaultValue: "Start a fresh lead thread" })}
            </button>
          )}
        </div>
      ) : null}

      {lead.error ? <p className="callout error" role="alert">{lead.error}</p> : null}
      <form className="lead-panel__reply" onSubmit={(event) => { event.preventDefault(); void send(); }}>
        <label className="sr-only" htmlFor="lead-reply">{t("lead.reply.label", { defaultValue: "Message to the lead" })}</label>
        <textarea id="lead-reply" ref={box} rows={2} className="text-area" value={text} disabled={resting}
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
        <button type="submit" className="primary-button lead-panel__send" disabled={resting || lead.busy || !text.trim()}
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
