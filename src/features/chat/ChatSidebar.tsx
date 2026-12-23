import { memo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Panel } from "../../components/Panel";
import type { ChatSession, WarmModel } from "../../types";
import { useChatSearch } from "./openChat";
import { filterSessions } from "./sessionSearch";
import { BoltIcon, ForkIcon } from "../../components/icons/ActionIcons";
import { formatFullTime, formatThreadTime, parseSessionTime } from "../../utils/chatTime";

/**
 * Phase 2.1: extracted from ChatTab.tsx. Sidebar listing chat sessions
 * with title/body search, pin / delete affordances, warm-model badges,
 * and the collapsible toggle. Renders nothing when collapsed (parent
 * removes it from the layout). Below 1180 px the same list opens in a
 * drawer (`ChatThreadList`), so the thread keeps the window's height.
 */
export interface ChatThreadListProps {
  sortedChatSessions: ChatSession[];
  activeChat: ChatSession | undefined;
  warmModels: WarmModel[];
  searchQuery: string;
  onSearchQueryChange: (query: string) => void;
  onSetActiveChatId: (id: string) => void;
  onToggleThreadPin: (session: ChatSession) => void;
  onDeleteSession: (sessionId: string) => void;
}

export interface ChatSidebarProps extends ChatThreadListProps {
  onCreateSession: () => void;
  onToggleCollapsed: () => void;
}

function ThreadTime({ updatedAt }: { updatedAt: string }) {
  const { i18n } = useTranslation("chat");
  const ms = parseSessionTime(updatedAt);
  if (ms == null) return <small>{updatedAt}</small>;
  return (
    <small>
      <time dateTime={new Date(ms).toISOString()} title={formatFullTime(ms, i18n.language)}>
        {formatThreadTime(ms, i18n.language)}
      </time>
    </small>
  );
}

interface RowActions {
  open: (id: string) => void;
  togglePin: (id: string) => void;
  remove: (id: string) => void;
}

/** One thread: a select button, with Pin and Delete as sibling buttons. Everything it gets is a plain value or stays
 * the same, so a row renders only when it changes (PF-7). `day` is today's date: its time is written by it. */
const ChatRow = memo(function ChatRow({ id, title, updatedAt, pinned, forkedAt, active, warm, actions }: {
  id: string;
  title: string;
  updatedAt: string;
  pinned: boolean;
  /** The number of the message it was forked from another thread at. */
  forkedAt: number | null;
  active: boolean;
  warm: boolean;
  day: string;
  actions: RowActions;
}) {
  const { t } = useTranslation("chat");
  const pinLabel = pinned
    ? t("sidebar.unpinThread", { title, defaultValue: "Unpin \"{title}\"" })
    : t("sidebar.pinThread", { title, defaultValue: "Pin \"{title}\"" });
  const deleteLabel = t("sidebar.deleteThread", { title, defaultValue: "Delete \"{title}\"" });
  return (
    <div className={`session-row${active ? " session-row--active" : ""}`}>
      <button
        className={active ? "session-button active" : "session-button"}
        type="button"
        aria-current={active ? "true" : undefined}
        onClick={() => actions.open(id)}
      >
        <div className="session-title-row">
          <strong>{title}</strong>
        </div>
        <div className="session-meta-row">
          <ThreadTime updatedAt={updatedAt} />
          {forkedAt !== null ? (
            <span
              className="badge session-fork-badge"
              title={t("sidebar.forkedFrom", {
                number: forkedAt,
                defaultValue: "Forked from another thread at message #{number}",
              })}
            >
              <ForkIcon width={12} height={12} /> {t("sidebar.forkBadge", { defaultValue: "fork" })}
            </span>
          ) : null}
          {warm ? (
            <span
              className="badge success session-warm-badge"
              title={t("sidebar.modelReadyTooltip", {
                defaultValue: "Model is already loaded — this chat will respond instantly with no reload time.",
              })}
            >
              <BoltIcon width={12} height={12} /> {t("sidebar.readyBadge", { defaultValue: "ready" })}
            </span>
          ) : null}
        </div>
      </button>
      <div className="session-actions">
        <button
          type="button"
          className={`session-icon-btn pin-icon${pinned ? " pinned" : ""}`}
          aria-pressed={pinned}
          aria-label={pinLabel}
          title={pinned
            ? t("sidebar.unpin", { defaultValue: "Unpin" })
            : t("sidebar.pin", { defaultValue: "Pin" })}
          onClick={() => actions.togglePin(id)}
        >
          <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M9.5 2.5l4 4-2 .5-2.5 2.5.5 3-1 1-2.5-2.5L3 13.5 2.5 13l3.5-3.5L3.5 7l1-1 3 .5L10 4z" />
          </svg>
        </button>
        <button
          type="button"
          className="session-icon-btn session-delete-icon"
          aria-label={deleteLabel}
          title={t("sidebar.deleteChat", { defaultValue: "Delete chat" })}
          onClick={() => actions.remove(id)}
        >
          <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" aria-hidden="true">
            <path d="M4 4l8 8M12 4l-8 8" />
          </svg>
        </button>
      </div>
    </div>
  );
});

/** The search box and the threads. */
export function ChatThreadList({
  sortedChatSessions,
  activeChat,
  warmModels,
  searchQuery,
  onSearchQueryChange,
  onSetActiveChatId,
  onToggleThreadPin,
  onDeleteSession,
}: ChatThreadListProps) {
  const { t } = useTranslation("chat");
  const found = useChatSearch(searchQuery);
  const filteredChatSessions = filterSessions(sortedChatSessions, searchQuery, found);
  const day = new Date().toDateString();
  const latest = useRef<RowActions>(null!);
  latest.current = {
    open: onSetActiveChatId,
    togglePin: (id) => {
      const session = sortedChatSessions.find((item) => item.id === id);
      if (session) onToggleThreadPin(session);
    },
    remove: onDeleteSession,
  };
  const [actions] = useState<RowActions>(() => ({
    open: (id) => latest.current.open(id),
    togglePin: (id) => latest.current.togglePin(id),
    remove: (id) => latest.current.remove(id),
  }));
  return (
    <div className="thread-list-panel">
      <div className="session-search">
        <input
          type="search"
          className="text-input session-search__input"
          placeholder={t("sidebar.searchThreadsPlaceholder", { defaultValue: "Search threads..." })}
          value={searchQuery}
          onChange={(event) => onSearchQueryChange(event.target.value)}
          aria-label={t("sidebar.searchThreadsAriaLabel", { defaultValue: "Search threads" })}
        />
        {searchQuery ? (
          <button
            type="button"
            className="session-search__clear"
            onClick={() => onSearchQueryChange("")}
            aria-label={t("sidebar.clearSearch", { defaultValue: "Clear search" })}
            title={t("sidebar.clearSearch", { defaultValue: "Clear search" })}
          >
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <line x1="18" y1="6" x2="6" y2="18" />
              <line x1="6" y1="6" x2="18" y2="18" />
            </svg>
          </button>
        ) : null}
      </div>
      {searchQuery && found && filteredChatSessions.length === 0 ? (
        <p className="muted-text" style={{ fontSize: 12, padding: "8px 4px", margin: 0 }}>
          {t("sidebar.noThreadsMatch", { query: searchQuery, defaultValue: "No threads match \"{query}\"." })}
        </p>
      ) : null}
      {!searchQuery && sortedChatSessions.length === 0 ? (
        <p className="muted-text session-list__empty">{t("sidebar.noChatsYet", { defaultValue: "No chats yet" })}</p>
      ) : null}
      <div className="session-list">
        {filteredChatSessions.map((session) => (
          <ChatRow
            key={session.id}
            id={session.id}
            title={session.title}
            updatedAt={session.updatedAt}
            pinned={Boolean(session.pinned)}
            forkedAt={session.parentSessionId ? (session.forkedAtMessageIndex ?? 0) + 1 : null}
            active={session.id === activeChat?.id}
            warm={Boolean(session.modelRef) && warmModels.some((w) => w.ref === session.modelRef)}
            day={day}
            actions={actions}
          />
        ))}
      </div>
    </div>
  );
}

export function ChatSidebar({ onCreateSession, onToggleCollapsed, ...listProps }: ChatSidebarProps) {
  const { t } = useTranslation("chat");
  return (
    <Panel
      title={t("sidebar.title", { defaultValue: "Chats" })}
      subtitle=""
      className="chat-column"
      actions={
        <>
          <button className="secondary-button" type="button" onClick={() => void onCreateSession()}>
            {t("sidebar.newThread", { defaultValue: "New thread" })}
          </button>
          <button
            className="secondary-button sidebar-collapse-toggle"
            type="button"
            onClick={onToggleCollapsed}
            title={t("sidebar.collapseChatList", { defaultValue: "Collapse chat list" })}
            aria-label={t("sidebar.collapseChatList", { defaultValue: "Collapse chat list" })}
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <polyline points="15 18 9 12 15 6" />
            </svg>
          </button>
        </>
      }
    >
      <ChatThreadList {...listProps} />
    </Panel>
  );
}
