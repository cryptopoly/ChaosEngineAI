import i18next from "i18next";
import type { ReactNode } from "react";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { ChatSession } from "../../types";
import { RagStatusBadge } from "../../components/RagStatusBadge";
import { downloadExport, type ExportFormat } from "./exportThread";
import { DocumentIcon } from "../../components/icons/ActionIcons";

/**
 * Phase 2.1: extracted from ChatTab.tsx. The thread header — title
 * editor, export menu, Call and Voice, document chips, and the optional
 * sidebar-expand toggle (rendered when the sidebar is collapsed). The
 * model, its capability chips, Load and Unload moved to the composer
 * row (ChatModelControl, D0177). Pure presentation; all mutating
 * actions go through the parent's handlers.
 */
export interface ChatHeaderProps {
  activeChat: ChatSession | undefined;
  threadTitleDraft: string;
  sidebarCollapsed: boolean;
  onToggleSidebar: () => void;
  onThreadTitleDraftChange: (title: string) => void;
  onRenameActiveThread: () => void;
  onDeleteSessionDocument: (sessionId: string, docId: string) => Promise<void>;
  onRefreshWorkspace: (preferredChatId?: string) => Promise<void>;
  onSetError: (msg: string | null) => void;
  /** Start a voice call; ``callBlockedReason`` explains why it is off. */
  onStartCall?: () => void;
  callBlockedReason?: string | null;
  /** The Voice button and popover next to Call (which voice reads, calls, dictation; what a call needs). */
  voiceControl?: ReactNode;
  /** Below 1180 px the thread list is a drawer: this opens it (a "Chats" button before the title). */
  onOpenThreadList?: () => void;
}

/** The thread's name as one heading; a click (or Enter) turns it into a text box, Enter or leaving it saves, Escape
 * puts the old name back. */
function ThreadTitle({
  title,
  draft,
  onDraftChange,
  onCommit,
}: {
  title: string;
  draft: string;
  onDraftChange: (title: string) => void;
  onCommit: () => void;
}) {
  const { t } = useTranslation("chat");
  const [editing, setEditing] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (editing) inputRef.current?.select();
  }, [editing]);
  if (editing) {
    return (
      <input
        ref={inputRef}
        className="text-input thread-title__input"
        type="text"
        value={draft}
        aria-label={t("header.threadName", { defaultValue: "Thread name" })}
        onChange={(event) => onDraftChange(event.target.value)}
        onBlur={() => {
          setEditing(false);
          void onCommit();
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            event.currentTarget.blur();
          } else if (event.key === "Escape") {
            event.preventDefault();
            event.stopPropagation();
            onDraftChange(title);
            setEditing(false);
          }
        }}
      />
    );
  }
  return (
    <h2 className="thread-title">
      <button
        type="button"
        className="thread-title__button"
        title={t("header.renameThread", { defaultValue: "Rename this thread" })}
        onClick={() => {
          onDraftChange(title);
          setEditing(true);
        }}
      >
        <span className="thread-title__text">{title}</span>
        <svg className="thread-title__pencil" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M12 20h9" />
          <path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z" />
        </svg>
      </button>
    </h2>
  );
}

/** Saves the thread as a file. The menu closes on Escape, on a press outside it and when the keyboard leaves it (SC-14). */
function ExportMenu({ chat }: { chat: ChatSession }) {
  const { t } = useTranslation("chat");
  const menuRef = useRef<HTMLDetailsElement>(null);
  const [open, setOpen] = useState(false);
  const close = () => menuRef.current?.removeAttribute("open");
  useEffect(() => {
    if (!open) return;
    const onPress = (event: PointerEvent) => {
      if (!menuRef.current?.contains(event.target as Node)) close();
    };
    document.addEventListener("pointerdown", onPress, true);
    return () => document.removeEventListener("pointerdown", onPress, true);
  }, [open]);
  return (
    <details
      ref={menuRef}
      className="thread-export-menu"
      onToggle={(event) => setOpen(event.currentTarget.open)}
      onBlur={(event) => {
        if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget as Node)) close();
      }}
      onKeyDown={(event) => {
        if (event.key !== "Escape" || !event.currentTarget.open) return;
        event.preventDefault(); // the same key stops a reply
        close();
        event.currentTarget.querySelector("summary")?.focus();
      }}
    >
      <summary
        className="secondary-button thread-export-menu__summary"
        title={t("header.exportThread", { defaultValue: "Export this thread" })}
        aria-label={t("header.exportThread", { defaultValue: "Export this thread" })}
      >
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
          <polyline points="7 10 12 15 17 10" />
          <line x1="12" y1="15" x2="12" y2="3" />
        </svg>
        <span>{t("header.export", { defaultValue: "Export" })}</span>
      </summary>
      <div className="thread-export-menu__content">
        {(["md", "json", "txt"] as ExportFormat[]).map((fmt) => (
          <button
            key={fmt}
            type="button"
            className="thread-export-menu__item"
            onClick={(event) => {
              event.preventDefault();
              downloadExport(chat, fmt);
              close();
            }}
          >
            {fmt === "md" ? "Markdown (.md)" : fmt === "json" ? "JSON (.json)" : i18next.t("chat:header.plainText", { defaultValue: "Plain text (.txt)" })}
          </button>
        ))}
      </div>
    </details>
  );
}

export function ChatHeader({
  activeChat,
  threadTitleDraft,
  sidebarCollapsed,
  onToggleSidebar,
  onThreadTitleDraftChange,
  onRenameActiveThread,
  onDeleteSessionDocument,
  onRefreshWorkspace,
  onSetError,
  onStartCall,
  callBlockedReason = null,
  voiceControl = null,
  onOpenThreadList,
}: ChatHeaderProps) {
  const { t } = useTranslation("chat");
  return (
    <>
      <div className="thread-toolbar">
        <div className="thread-title-row">
          {onOpenThreadList ? (
            <button
              type="button"
              className="secondary-button sidebar-expand-toggle thread-list-open"
              onClick={onOpenThreadList}
              title={t("header.openChatList", { defaultValue: "Show all chats" })}
              aria-haspopup="dialog"
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <line x1="4" y1="6" x2="20" y2="6" />
                <line x1="4" y1="12" x2="20" y2="12" />
                <line x1="4" y1="18" x2="20" y2="18" />
              </svg>
              <span>{t("header.chatsLabel", { defaultValue: "Chats" })}</span>
            </button>
          ) : sidebarCollapsed ? (
            <button
              type="button"
              className="secondary-button sidebar-expand-toggle"
              onClick={onToggleSidebar}
              title={t("header.expandChatList", { defaultValue: "Expand chat list" })}
              aria-label={t("header.expandChatList", { defaultValue: "Expand chat list" })}
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <polyline points="9 18 15 12 9 6" />
              </svg>
              <span style={{ fontSize: 11 }}>{t("header.chatsLabel", { defaultValue: "Chats" })}</span>
            </button>
          ) : null}
          {activeChat ? (
            <ThreadTitle
              title={activeChat.title}
              draft={threadTitleDraft}
              onDraftChange={onThreadTitleDraftChange}
              onCommit={onRenameActiveThread}
            />
          ) : null}
        </div>
        <div className="thread-toolbar-actions">
          {activeChat && activeChat.messages.length > 0 && !activeChat.unread ? (
            <ExportMenu chat={activeChat} />
          ) : null}
          {onStartCall ? (
            <button
              className="secondary-button chat-call-button"
              type="button"
              disabled={Boolean(callBlockedReason)}
              title={callBlockedReason ?? t("header.startCall", { defaultValue: "Talk with the model by voice" })}
              aria-label={t("header.startCall", { defaultValue: "Talk with the model by voice" })}
              onClick={onStartCall}
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M22 16.9v3a2 2 0 0 1-2.2 2 19.8 19.8 0 0 1-8.6-3.1 19.5 19.5 0 0 1-6-6A19.8 19.8 0 0 1 2.1 4.2 2 2 0 0 1 4.1 2h3a2 2 0 0 1 2 1.7c.1.9.4 1.8.7 2.7a2 2 0 0 1-.5 2.1L8 9.8a16 16 0 0 0 6 6l1.3-1.3a2 2 0 0 1 2.1-.4c.9.3 1.8.6 2.7.7a2 2 0 0 1 1.7 2z" />
              </svg>
              {t("header.call", { defaultValue: "Call" })}
            </button>
          ) : null}
          {voiceControl}
        </div>
        {activeChat?.documents && activeChat.documents.length > 0 ? (
          <div className="session-documents">
            {activeChat.documents.map((doc) => (
              <span key={doc.id} className="session-document-chip" title={t("header.documentInfo", { count: doc.chunkCount, size: (doc.sizeBytes / 1024).toFixed(0), defaultValue: "{count, plural, one {# chunk} other {# chunks}} · {size} KB" })}>
                <DocumentIcon width={14} height={14} /> {doc.originalName}
                <button
                  type="button"
                  className="session-document-remove"
                  onClick={async () => {
                    if (!activeChat) return;
                    try {
                      await onDeleteSessionDocument(activeChat.id, doc.id);
                      await onRefreshWorkspace(activeChat.id);
                    } catch (err) {
                      onSetError(err instanceof Error ? err.message : t("common:actionErrors.unknown", { defaultValue: "Unknown error" }));
                    }
                  }}
                >
                  &times;
                </button>
              </span>
            ))}
            <RagStatusBadge />
          </div>
        ) : null}
      </div>
    </>
  );
}
