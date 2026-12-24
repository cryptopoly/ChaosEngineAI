import type { MouseEvent, ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { ModelActionIcon, type ActionIconName } from "../ModelActionIcons";
import { downloadActionsFor, type DownloadActionKind, type DownloadActionSpec } from "./downloadActions";
import type { ResolvedModelStatus } from "./modelStatus";
import { useRowFocus } from "./useRowFocus";
import { guardClicks } from "../../utils/clickGuard";

/** A launch action of an installed row: Generate (image / video), Chat or
 * Load for server (chat). */
export interface ModelLaunchAction {
  id: string;
  icon: ActionIconName;
  label: string;
  onClick: () => void;
  disabled?: boolean;
  title?: string;
  /** Shown as a destructive item in the menu. */
  danger?: boolean;
  /** The row button's visible word when ``label`` is too long for the action column; ``label`` stays its name and
   * tooltip (CHAT-6). */
  shortLabel?: string;
}

export interface ModelDownloadControlsProps {
  status: ResolvedModelStatus;
  /** The model's name, for the accessible names of its button and menu: a page has a hundred of each (MS-14). */
  name: string;
  /** What stays the same when the table draws the row somewhere else (its repository): the keyboard moves along. */
  row?: string;
  /** Nothing can run the model yet (FU-061): one disabled button. */
  trackedOnly?: boolean;
  trackedOnlyTitle?: string;
  /** Why this computer cannot use the model at all (its engine cannot be installed): Download, Resume, Retry and the
   * launch are off and say so. Its files can still be deleted. */
  blocked?: string | null;
  /** Per-area label overrides ("Delete shared text encoder" on video...). */
  labels?: Partial<Record<DownloadActionKind, string>>;
  /** Download, Resume and Retry. */
  onDownload: () => void;
  onPause: () => void;
  /** Cancel an in-flight download, or delete a paused / failed one. */
  onCancel: () => void;
  /** Delete the files of an installed or partial model. The caller asks
   * for confirmation (``confirmAndDelete``). Omit to hide the button. */
  onDeleteModel?: () => void;
  /** ``false`` hides the transfer buttons of a row with nothing to
   * download (``downloadActionsFor`` option). Default ``true``. */
  canDownload?: boolean;
  /** Primary launch action, shown on installed rows only. */
  launch?: ModelLaunchAction | null;
  /** Secondary launch actions, in the "More actions" menu (installed rows). */
  overflow?: ModelLaunchAction[];
  /** Other actions of the row in any state (Show in folder, Open on Hugging Face), in the "More actions" menu. */
  menu?: ModelLaunchAction[];
  /** Extra buttons after the menu. Prefer ``menu``: a row shows one action and a menu (D0179). */
  trailing?: ReactNode;
}

function MoreIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" focusable="false">
      <circle cx="5" cy="12" r="1.8" />
      <circle cx="12" cy="12" r="1.8" />
      <circle cx="19" cy="12" r="1.8" />
    </svg>
  );
}

function closeMenu(event: MouseEvent<HTMLElement>) {
  const menu = event.currentTarget.closest("details");
  if (!menu) return;
  // A closed menu hides the item that has the keyboard, and the next Tab would start at the top of the page.
  if (menu.contains(document.activeElement)) menu.querySelector("summary")?.focus({ preventScroll: true });
  menu.removeAttribute("open");
}

/** A small menu of secondary actions. Uses <details> so it needs no state, its items are in the page
 * for a reader and a test while it is closed, and it closes when an item is chosen or focus leaves it. */
export function ModelActionMenu({ actions, label }: { actions: ModelLaunchAction[]; label?: string }) {
  const { t } = useTranslation("library");
  if (actions.length === 0) return null;
  const menuLabel = label ?? t("models.action.more", { defaultValue: "More actions" });
  return (
    <details
      className="model-action-menu"
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) event.currentTarget.removeAttribute("open");
      }}
      onKeyDown={(event) => {
        if (event.key !== "Escape" || !event.currentTarget.open) return;
        event.currentTarget.removeAttribute("open");
        event.currentTarget.querySelector("summary")?.focus();
      }}
    >
      <summary className="secondary-button icon-button action-icon-button" title={menuLabel} aria-label={menuLabel}>
        <MoreIcon />
        <span className="sr-only">{menuLabel}</span>
      </summary>
      <div className="model-action-menu__list" role="menu">
        {actions.map((action) => (
          <button
            key={action.id}
            type="button"
            role="menuitem"
            className={`model-action-menu__item${action.danger ? " model-action-menu__item--danger" : ""}`}
            data-action={action.id}
            disabled={action.disabled}
            aria-label={action.label}
            title={action.title}
            onClick={(event) => {
              closeMenu(event);
              guardClicks(event);
              action.onClick();
            }}
          >
            {action.label}
          </button>
        ))}
      </div>
    </details>
  );
}

/** The transfer actions a row shows as its one button; the others go to the menu. */
const BUTTON_KINDS: readonly DownloadActionKind[] = ["download", "resume", "retry", "pause", "trackedOnly"];
/** The word on the button; the button's accessible name stays the full label ("Download model"). */
const SHORT_LABELS: Partial<Record<DownloadActionKind, { key: string; defaultLabel: string }>> = {
  download: { key: "models.action.short.download", defaultLabel: "Download" },
  resume: { key: "models.action.short.resume", defaultLabel: "Resume" },
  retry: { key: "models.action.short.retry", defaultLabel: "Retry" },
  pause: { key: "models.action.short.pause", defaultLabel: "Pause" },
  trackedOnly: { key: "models.action.short.trackedOnly", defaultLabel: "Tracked only" },
};

/**
 * The one action of a row and its menu (D0179). The button is what the row's state calls for: the
 * launch action of an installed model, otherwise Download, Resume, Retry or Pause. Everything else
 * (the other launch actions, Cancel, Delete, Show in folder, the model page) is in "More actions".
 */
export function ModelDownloadControls({
  status,
  name,
  row,
  trackedOnly,
  trackedOnlyTitle,
  blocked,
  labels,
  onDownload,
  onPause,
  onCancel,
  onDeleteModel,
  canDownload,
  launch,
  overflow,
  menu,
  trailing,
}: ModelDownloadControlsProps) {
  const { t } = useTranslation("library");
  const focusRef = useRowFocus(row);
  const named = (action: string) => t("models.action.forModel", { defaultValue: "{action}: {name}", action, name });
  const actions = downloadActionsFor(status, { trackedOnly, canDeleteModel: Boolean(onDeleteModel), canDownload });
  const installed = status.state === "installed" && !trackedOnly;
  const showLaunch = installed && Boolean(launch);

  function handlerFor(kind: DownloadActionKind): (() => void) | undefined {
    switch (kind) {
      case "download":
      case "resume":
      case "retry":
        return onDownload;
      case "pause":
        return onPause;
      case "cancel":
      case "deleteDownload":
        return onCancel;
      case "deleteModel":
        return onDeleteModel;
      default:
        return undefined;
    }
  }
  const labelFor = (action: DownloadActionSpec) => labels?.[action.kind] ?? t(action.labelKey, { defaultValue: action.defaultLabel });

  const buttonAction = showLaunch ? null : actions.find((action) => BUTTON_KINDS.includes(action.kind)) ?? null;
  const items: ModelLaunchAction[] = [
    ...(installed ? overflow ?? [] : []),
    ...(menu ?? []),
    ...actions
      .filter((action) => action !== buttonAction)
      .map((action) => ({
        id: action.kind,
        icon: action.icon,
        label: labelFor(action),
        onClick: () => handlerFor(action.kind)?.(),
        disabled: action.disabled,
        danger: action.danger,
      })),
  ];

  const downloadBlocked = Boolean(blocked) && buttonAction !== null && ["download", "resume", "retry"].includes(buttonAction.kind);
  const short = buttonAction ? SHORT_LABELS[buttonAction.kind] : undefined;
  return (
    <div ref={focusRef} className="media-model-actions model-download-controls">
      {/* One button for every state, so the keyboard stays on it while the state changes. */}
      {showLaunch && launch ? (
        <button
          type="button"
          className="primary-button model-row-action"
          disabled={launch.disabled || Boolean(blocked)}
          aria-label={launch.label}
          title={blocked ?? launch.title ?? launch.label}
          onClick={launch.onClick}
        >
          <ModelActionIcon name={launch.icon} />
          <span>{launch.shortLabel ?? launch.label}</span>
        </button>
      ) : buttonAction ? (
        <button
          type="button"
          className="secondary-button model-row-action"
          disabled={buttonAction.disabled || downloadBlocked}
          aria-label={named(labelFor(buttonAction))}
          title={
            buttonAction.kind === "trackedOnly"
              ? trackedOnlyTitle ?? labelFor(buttonAction)
              : downloadBlocked ? blocked ?? undefined : labelFor(buttonAction)
          }
          data-action={buttonAction.kind}
          onClick={(event) => {
            guardClicks(event);
            handlerFor(buttonAction.kind)?.();
          }}
        >
          <ModelActionIcon name={buttonAction.icon} />
          <span>{short ? t(short.key, { defaultValue: short.defaultLabel }) : labelFor(buttonAction)}</span>
        </button>
      ) : null}
      <ModelActionMenu actions={items} label={named(t("models.action.more", { defaultValue: "More actions" }))} />
      {trailing}
    </div>
  );
}
