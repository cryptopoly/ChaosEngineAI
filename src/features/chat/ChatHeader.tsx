import type { ReactNode } from "react";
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
}: ChatHeaderProps) {
  const { t } = useTranslation("chat");
  return (
    <>
      {sidebarCollapsed ? (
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
      <div className="thread-toolbar">
        <label className="thread-title-field">
          {t("header.threadName", { defaultValue: "Thread name" })}
          <input
            className="text-input"
            type="text"
            value={threadTitleDraft}
            onChange={(event) => onThreadTitleDraftChange(event.target.value)}
            onBlur={() => void onRenameActiveThread()}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                void onRenameActiveThread();
              }
            }}
          />
        </label>
        <div className="thread-toolbar-actions">
          {activeChat && activeChat.messages.length > 0 ? (
            <details className="thread-export-menu">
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
                      downloadExport(activeChat, fmt);
                      const details = (event.currentTarget.closest("details")) as HTMLDetailsElement | null;
                      if (details) details.open = false;
                    }}
                  >
                    {fmt === "md" ? "Markdown (.md)" : fmt === "json" ? "JSON (.json)" : "Plain text (.txt)"}
                  </button>
                ))}
              </div>
            </details>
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
              <span key={doc.id} className="session-document-chip" title={`${doc.chunkCount} chunks · ${(doc.sizeBytes / 1024).toFixed(0)} KB`}>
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
                      onSetError(err instanceof Error ? err.message : "Delete failed");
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
