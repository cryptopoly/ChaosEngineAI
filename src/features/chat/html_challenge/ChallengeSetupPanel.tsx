/**
 * Header / setup section of the HTML Challenge tab — title +
 * prompt inputs, history dropdown, layout toggle, file actions, and
 * the primary action button (Run / Cancel / Use Prompt).
 *
 * The composition root keeps run/retry orchestration and full state
 * ownership; this is just the chrome around it.
 */

import { useTranslation } from "react-i18next";
import {
  type HtmlChallengeLayoutMode,
  type HtmlChallengeManifest,
  stackedLayoutLabel,
} from "../htmlChallengeHelpers";
import { ChallengeHistoryCombobox } from "./ChallengeHistoryCombobox";

interface ChallengeSetupPanelProps {
  title: string;
  prompt: string;
  busy: boolean;
  manifest: HtmlChallengeManifest | null;
  challenges: HtmlChallengeManifest[];
  selectedChallengeId: string;
  historySearch: string;
  historyOpen: boolean;
  loadingChallengeId: string | null;
  layoutMode: HtmlChallengeLayoutMode;
  slotCount: number;
  completedChallenge: boolean;
  completedValidChallenge: boolean;
  canRunChallenge: boolean;
  /** Every slot has a model; with the title and prompt it says what Run still needs (CHAT-21). */
  modelsPicked?: boolean;
  onTitleChange: (value: string) => void;
  onPromptChange: (value: string) => void;
  onLayoutModeChange: (mode: HtmlChallengeLayoutMode) => void;
  onHistorySearchChange: (value: string) => void;
  onHistoryOpenChange: (open: boolean) => void;
  onLoadChallenge: (id: string) => void;
  onDeleteChallenge: (id: string, label: string) => void;
  onNewChallenge: () => void;
  onAddSlot: () => void;
  onCancelChallenge: () => void;
  onRunChallenge: () => void;
  onUsePromptInNewChallenge: () => void;
  onRevealPath: (path: string) => void;
  onOpenFilePath: (path: string) => void;
  onBrowsePrompts: () => void;
}

export function ChallengeSetupPanel({
  title,
  prompt,
  busy,
  manifest,
  challenges,
  selectedChallengeId,
  historySearch,
  historyOpen,
  loadingChallengeId,
  layoutMode,
  slotCount,
  completedChallenge,
  completedValidChallenge,
  canRunChallenge,
  modelsPicked = true,
  onTitleChange,
  onPromptChange,
  onLayoutModeChange,
  onHistorySearchChange,
  onHistoryOpenChange,
  onLoadChallenge,
  onDeleteChallenge,
  onNewChallenge,
  onAddSlot,
  onCancelChallenge,
  onRunChallenge,
  onUsePromptInNewChallenge,
  onRevealPath,
  onOpenFilePath,
  onBrowsePrompts,
}: ChallengeSetupPanelProps) {
  const { t } = useTranslation("chat");
  // CHAT-21: a greyed Run says why.
  const runNeeds = [
    modelsPicked ? null : t("htmlChallenge.runNeeds.models", { defaultValue: "Pick a model for each slot" }),
    title.trim() ? null : t("htmlChallenge.runNeeds.title", { defaultValue: "Add a title" }),
    prompt.trim() ? null : t("htmlChallenge.runNeeds.prompt", { defaultValue: "Write a prompt" }),
  ].filter(Boolean);
  const showRunHint = !busy && !completedValidChallenge && !canRunChallenge && runNeeds.length > 0;
  return (
    <section className="panel html-challenge-setup-panel html-challenge-setup-panel--compact">
      <div className="html-challenge-setup-actions">
        {challenges.length > 0 ? (
          <div className="html-challenge-history-row">
            <button
              className="secondary-button"
              type="button"
              disabled={busy || (!manifest && !selectedChallengeId)}
              onClick={onNewChallenge}
            >
              {t("htmlChallenge.actions.newChallenge", { defaultValue: "New Challenge" })}
            </button>
            <ChallengeHistoryCombobox
              challenges={challenges}
              selectedChallengeId={selectedChallengeId}
              historySearch={historySearch}
              historyOpen={historyOpen}
              busy={busy}
              loadingChallengeId={loadingChallengeId}
              onHistorySearchChange={onHistorySearchChange}
              onHistoryOpenChange={onHistoryOpenChange}
              onLoadChallenge={onLoadChallenge}
              onDeleteChallenge={onDeleteChallenge}
            />
          </div>
        ) : null}
        <div className="html-challenge-setup-actions-spacer" />
        <span className="html-challenge-layout-label" aria-hidden="true">
          {t("htmlChallenge.layoutLabel", { defaultValue: "Layout" })}
        </span>
        <div className="html-challenge-layout-toggle" role="group" aria-label={t("htmlChallenge.layoutToggleAria", { defaultValue: "HTML challenge layout" })}>
          <button
            className={layoutMode === "row" ? "active" : ""}
            type="button"
            onClick={() => onLayoutModeChange("row")}
          >
            {t("htmlChallenge.layoutRow", { defaultValue: "Row" })}
          </button>
          <button
            className={layoutMode === "stacked" ? "active" : ""}
            type="button"
            onClick={() => onLayoutModeChange("stacked")}
          >
            {stackedLayoutLabel(slotCount)}
          </button>
        </div>
        {manifest?.folderPath ? (
          <button
            className="secondary-button"
            type="button"
            onClick={() => onRevealPath(manifest.folderPath)}
          >
            {t("htmlChallenge.actions.openFolder", { defaultValue: "Open Folder" })}
          </button>
        ) : null}
        {manifest?.settingsPath ? (
          <button
            className="secondary-button"
            type="button"
            onClick={() => onOpenFilePath(manifest.settingsPath!)}
          >
            {t("htmlChallenge.actions.openSettings", { defaultValue: "Open Settings" })}
          </button>
        ) : null}
        {!completedChallenge ? (
          <button className="secondary-button" type="button" onClick={onAddSlot} disabled={busy || slotCount >= 4}>
            {t("htmlChallenge.actions.addModel", { defaultValue: "Add model" })}
          </button>
        ) : null}
        {busy ? (
          <button className="secondary-button" type="button" onClick={onCancelChallenge}>{t("htmlChallenge.actions.cancel", { defaultValue: "Cancel" })}</button>
        ) : completedValidChallenge ? (
          <button
            className="primary-button"
            type="button"
            onClick={onUsePromptInNewChallenge}
          >
            {t("htmlChallenge.actions.usePromptInNewChallenge", { defaultValue: "Use Prompt in New Challenge" })}
          </button>
        ) : (
          <button
            className="primary-button"
            type="button"
            onClick={onRunChallenge}
            disabled={!canRunChallenge}
            aria-describedby={showRunHint ? "html-challenge-run-hint" : undefined}
          >
            {manifest
              ? t("htmlChallenge.actions.runNewChallenge", { defaultValue: "Run New Challenge" })
              : t("htmlChallenge.actions.runChallenge", { defaultValue: "Run Challenge" })}
          </button>
        )}
      </div>
      {showRunHint ? (
        <p id="html-challenge-run-hint" className="html-challenge-run-hint muted-text">
          {runNeeds.join(" · ")}
        </p>
      ) : null}
      <div className="html-challenge-controls">
        <input
          className="text-input"
          type="text"
          value={title}
          onChange={(event) => onTitleChange(event.target.value)}
          placeholder={t("htmlChallenge.titlePlaceholder", { defaultValue: "Challenge title" })}
          aria-label={t("htmlChallenge.titlePlaceholder", { defaultValue: "Challenge title" })}
          disabled={busy}
        />
        <div className="html-challenge-prompt-head">
          <span className="eyebrow">{t("htmlChallenge.promptLabel", { defaultValue: "Challenge prompt" })}</span>
          <button
            className="secondary-button"
            type="button"
            disabled={busy}
            onClick={onBrowsePrompts}
          >
            {t("htmlChallenge.actions.browsePrompts", { defaultValue: "Prompt library" })}
          </button>
        </div>
        <textarea
          className="text-input html-challenge-prompt"
          value={prompt}
          onChange={(event) => onPromptChange(event.target.value)}
          placeholder={t("htmlChallenge.promptPlaceholder", { defaultValue: "Prompt all selected models with the same webpage challenge..." })}
          aria-label={t("htmlChallenge.promptLabel", { defaultValue: "Challenge prompt" })}
          disabled={busy}
        />
      </div>
    </section>
  );
}
