/**
 * One catalogue, library or download row of Chat > Models: its cells, tags,
 * launch actions and expanded detail. While searching it shows the Hugging
 * Face columns, and its detail gains the size picker of that repository.
 */

import { sourceKindText } from "../../utils/library";
import type { CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import { useHubStatsItems } from "../../hooks/useHubStatsItems";
import type { TFunction } from "i18next";
import type { DownloadStatus } from "../../api";
import type { LibraryItem, ModelVariant } from "../../types";
import { CAPABILITY_META } from "../../constants";
import { ModelActionIcon } from "../../components/ModelActionIcons";
import { LicenceNote } from "../../components/LicenceChip";
import { adviceReason } from "../../components/studio/adviceText";
import {
  FitBadge,
  ModelCard,
  ModelDetailList,
  ModelDownloadControls,
  confirmAndDelete,
  confirmAndDeleteDownload,
  fitLabel,
  type ModelLaunchAction,
  type ModelRow,
} from "../../components/models";
import type { ChatModelEntry } from "../../components/models/adapters/chat";
import type { HubSearchState } from "../../hooks/useHubSearch";
import { downloadSizeTooltip, knownDownloadTotalGb, number, sizeLabel } from "../../utils";
import { memoryFitBucket } from "./memoryFit";
import { HubRepoPanel } from "./hub/HubRepoPanel";
import { DetailTrigger, HubDirectLoad, statCells } from "./hub/HubRow";
import { downloadFileFor } from "./hub/hubData";

export type ChatLaunchAction = "chat" | "server" | "thread";

/** What a row needs while the table also shows Hugging Face results. */
export interface ChatRowSearch {
  hub: HubSearchState;
}

export interface ChatModelRowProps {
  row: ModelRow<ChatModelEntry>;
  search: ChatRowSearch | null;
  expanded: boolean;
  onToggleExpanded: () => void;
  isFavorite: boolean;
  onToggleFavoriteModel?: (ref: string) => void;
  /** The model Start here recommends to start with, while no chat model is on disk. */
  startHere?: boolean;
  availableMemoryGb?: number | null;
  fileRevealLabel: string;
  onLinkToSharedFolder: (path: string, repo?: string) => void;
  onDownloadModel: (repo: string, file?: string) => void;
  onCancelModelDownload: (repo: string) => void;
  /** ``path``: the folder of the row, when the repository can lie in several model folders. */
  onDeleteModelDownload: (repo: string, path?: string) => void;
  onDeleteModel: (item: LibraryItem) => void;
  onPrepareCatalogConversion: (variant: ModelVariant) => void;
  onOpenModelSelector: (action: ChatLaunchAction, preselectedKey?: string) => void;
  onOpenFamilyDetails: (familyId: string) => void;
  onOpenExternalUrl: (url: string) => void;
  onRevealPath: (path: string) => void;
}

/** The launch actions of an installed row (lead's decision): the primary
 * button starts a new thread with the model; the menu offers "Use in this
 * chat" (re-point the active thread) and "Load for server". All three
 * preselect this row's model in the launch modal and are disabled when
 * the host cannot run it. */
export function chatLaunchActions(
  entry: ChatModelEntry,
  onOpenModelSelector: (action: ChatLaunchAction, preselectedKey?: string) => void,
  t: TFunction<"library">,
): { launch: ModelLaunchAction; overflow: ModelLaunchAction[] } {
  const key = entry.source.launchKey ?? undefined;
  const disabled = !entry.hostCompatible;
  const title = disabled ? t("models.card.incompatible", { defaultValue: "Cannot run on this machine" }) : undefined;
  return {
    launch: {
      id: "thread",
      icon: "chat",
      label: t("models.chat.newThread", { defaultValue: "Chat in a new thread" }),
      shortLabel: t("models.chat.newThreadShort", { defaultValue: "Chat" }),
      onClick: () => onOpenModelSelector("thread", key),
      disabled,
      title,
    },
    overflow: [
      {
        id: "chat",
        icon: "chat",
        label: t("models.chat.useInThisChat", { defaultValue: "Use in this chat" }),
        onClick: () => onOpenModelSelector("chat", key),
        disabled,
        title,
      },
      {
        id: "server",
        icon: "server",
        label: t("onlineModels.action.loadForServer", { defaultValue: "Load for server" }),
        onClick: () => onOpenModelSelector("server", key),
        disabled,
        title,
      },
    ],
  };
}

/** Text-only capability chips (no emoji), coloured like the filter chips. */
function CapabilityBadges({ capabilities, max, t }: { capabilities: string[]; max: number; t: TFunction<"library"> }) {
  if (capabilities.length === 0) return null;
  return (
    <span className="capability-strip">
      {capabilities.slice(0, max).map((capability) => {
        const meta = CAPABILITY_META[capability];
        return (
          <span
            key={capability}
            className="capability-icon"
            title={t(`onlineModels.capability.title.${capability}`, { defaultValue: meta?.title ?? capability })}
            style={meta ? ({ borderColor: `${meta.color}40`, color: meta.color, "--cap-color": meta.color } as CSSProperties) : undefined}
          >
            {t(`onlineModels.capability.short.${capability}`, { defaultValue: meta?.shortLabel ?? capability })}
          </span>
        );
      })}
    </span>
  );
}

export function ChatModelRow(props: ChatModelRowProps) {
  const {
    search,
    expanded,
    onToggleExpanded,
    isFavorite,
    onToggleFavoriteModel,
    startHere = false,
    availableMemoryGb,
    fileRevealLabel,
    onLinkToSharedFolder,
    onDownloadModel,
    onCancelModelDownload,
    onDeleteModelDownload,
    onDeleteModel,
    onPrepareCatalogConversion,
    onOpenModelSelector,
    onOpenFamilyDetails,
    onOpenExternalUrl,
    onRevealPath,
  } = props;
  const { t, i18n } = useTranslation("library");
  const hubStatsItems = useHubStatsItems();
  function downloadDetail(download: DownloadStatus): string {
    const size = downloadSizeTooltip(download);
    const text = !size
      ? download.state === "cancelled"
        ? t("myModels.download.paused", { defaultValue: "Download paused." })
        : t("myModels.download.inProgress", { defaultValue: "Download in progress." })
      : (download.downloadedGb ?? 0) > 0 && knownDownloadTotalGb(download) !== null
        ? t("myModels.download.downloadedDetail", { defaultValue: "{size} downloaded.", size })
        : size; // "0.1 GB downloaded", "4.0 GB total": a sentence of its own
    return download.label ? `${download.label} · ${text}` : text;
  }

  function fallbackFitBadge(entry: ChatModelEntry) {
    const variant = entry.source.variant;
    if (entry.source.kind !== "catalog" || !variant) return null;
    const fit = memoryFitBucket(variant, availableMemoryGb);
    if (fit.kind === "unknown") return null;
    const available = availableMemoryGb?.toFixed(1);
    const title =
      fit.kind === "comfortable"
        ? t("onlineModels.memory.comfortable", { defaultValue: "Fits comfortably in {available} GB available", available })
        : fit.kind === "tight"
          ? t("onlineModels.memory.tight", {
              defaultValue: "Fits but tight against {available} GB available — close other apps before loading",
              available,
            })
          : t("onlineModels.memory.over", {
              defaultValue: "Estimated {estimated} GB exceeds {available} GB available — try a smaller quantisation",
              estimated: variant.estimatedMemoryGb?.toFixed?.(1) ?? "?",
              available,
            });
    return (
      <span className={`memory-fit-badge memory-fit-badge--${fit.kind}`} title={title}>
        {t(`onlineModels.memory.${fit.kind}Label`, { defaultValue: fit.label })}
      </span>
    );
  }

  const { entry, status } = props.row;
  const source = entry.source;
  const { variant, family } = source;
  const item = source.kind === "download" ? null : source.item;
  const download = status.download;
  const transferRepo = download?.repo ?? entry.downloadKey;
  const canDownload = Boolean(transferRepo);
  const inTransfer = status.state === "downloading" || status.state === "paused" || status.state === "failed";
  const favoriteRef = item ? source.favoriteRef : null;
  const hubModel = search?.hub.results.find((model) => model.repo.toLowerCase() === (entry.repo ?? "").toLowerCase());
  // The size picker needs a repository on Hugging Face; a folder on disk may only look like one.
  const hubRepo = search && entry.repo && (hubModel || source.kind !== "library") ? hubModel?.repo ?? entry.repo : null;
  // A pasted repo or link opens its row; the toggle then closes it.
  const pasted = Boolean(search?.hub.exact && hubModel);
  const isExpanded = pasted ? !expanded : expanded;
  const picked = hubRepo ? search?.hub.picked[hubRepo] : undefined;
  // The Hub's figures: from the results, else from the repository itself once it has been read.
  const hubFigures = hubModel ?? (hubRepo ? search?.hub.details[hubRepo]?.info ?? undefined : undefined);

  const subtitle =
    source.kind === "catalog"
      ? undefined
      : item?.directoryLabel || entry.provider || undefined;

  const badges = (
    <>
      {source.sourceKind ? <span className="badge muted">{sourceKindText(source.sourceKind)}</span> : null}
      {source.kind === "download" ? (
        <span className="badge muted">{t("models.chat.sourceDownload", { defaultValue: "Download" })}</span>
      ) : null}
      <CapabilityBadges capabilities={entry.capabilities ?? []} max={5} t={t} />
      {source.kind === "catalog" && variant?.licence ? <LicenceNote licence={variant.licence} onOpenLink={onOpenExternalUrl} /> : null}
    </>
  );

  // What state the row is in stays on the row; the tags above go to the expanded row.
  const showsActiveDownload = Boolean(inTransfer && download && (item || source.kind === "download"));
  const showsDownloadDetail = (status.state === "downloading" || status.state === "paused") && Boolean(download);
  const leadPick = source.variant?.advice?.find((pick) => pick.job === "film-lead" && pick.pick === "best") ?? null;
  const notices = startHere || leadPick || isFavorite || showsActiveDownload || showsDownloadDetail || status.state === "broken" ? (
    <>
      {startHere ? (
        <span className="badge accent models-film-lead" data-start-here="">
          {t("dashboard:firstModel.badge", { defaultValue: "Recommended to start with" })}
        </span>
      ) : null}
      {/* The chat model recommended to lead a film on this computer (catalogue advice); the reason is its tooltip. */}
      {leadPick ? (
        <span className="badge accent models-film-lead" title={adviceReason(leadPick)} data-film-lead="">
          {t("models.chat.filmLead", { defaultValue: "Recommended to lead a film" })}
        </span>
      ) : null}
      {isFavorite ? (
        <span className="badge muted models-favourite-chip">
          <ModelActionIcon name="star" />
          {t("models.chat.favourite", { defaultValue: "Favourite" })}
        </span>
      ) : null}
      {showsActiveDownload && download ? (
        <span className="badge muted" title={downloadSizeTooltip(download)}>
          {t("myModels.badge.activeDownload", { defaultValue: "Active download" })}
        </span>
      ) : null}
      {showsDownloadDetail && download ? (
        <span className="library-download-tag">
          <small className="library-download-reason">{downloadDetail(download)}</small>
        </span>
      ) : null}
      {status.state === "broken" ? (
        <span className="broken-tag">
          <span className="badge warning">{t("myModels.badge.broken", { defaultValue: "BROKEN" })}</span>
          <small className="broken-reason">
            {entry.broken?.reason || t("myModels.status.incompleteReason", { defaultValue: "Incomplete or broken" })}
          </small>
        </span>
      ) : null}
    </>
  ) : null;

  const hasFiles = Boolean(item);
  const catalogSize = variant && source.kind === "catalog" && item && variant.sizeGb > 0 ? variant.sizeGb : null;
  const cells = [
    <>
      <span>{source.displayFormat || "-"}</span>
      {source.displayQuantization ? <small>{source.displayQuantization}</small> : null}
    </>,
    <>{source.displayBackend || "-"}</>,
    <>
      <span
        title={
          catalogSize
            ? t("models.chat.sizeTitle", {
                defaultValue: "{onDisk} on disk; the catalog lists {catalog}",
                onDisk: entry.sizeLabel ?? "",
                catalog: sizeLabel(catalogSize),
              })
            : undefined
        }
      >
        {entry.sizeLabel}
      </span>
      {source.paramsB ? <small>{number(source.paramsB)}B</small> : null}
    </>,
    <span
      className="media-model-memory models-memory-cell"
      title={hasFiles ? t("myModels.tooltip.ram", { defaultValue: "Rough resident memory at 8K context (weights + KV + framework)" }) : undefined}
    >
      <span>{source.ramGb != null ? `~${number(source.ramGb)} GB` : "?"}</span>
      {entry.fit ? <FitBadge fit={entry.fit} /> : fallbackFitBadge(entry)}
    </span>,
    <span
      title={hasFiles ? t("myModels.tooltip.compressed", { defaultValue: "Rough resident memory with a compressed KV cache strategy" }) : undefined}
    >
      {source.compressedGb != null ? `~${number(source.compressedGb)} GB` : "?"}
    </span>,
    <>{source.contextWindow ?? ""}</>,
    <>{entry.releaseLabel ?? "-"}</>,
  ];

  const shownCells = search
    ? [
        <>
          {cells[0]}
          {hubRepo ? <DetailTrigger repo={hubRepo} onVisible={search.hub.loadDetail} /> : null}
        </>,
        <span className="hub-size">
          <span>{entry.sizeLabel}</span>
          {entry.fit ? <FitBadge fit={entry.fit} /> : fallbackFitBadge(entry)}
        </span>,
        ...statCells(hubFigures, i18n.language),
        cells[1],
        cells[4],
        cells[5],
        cells[6],
      ]
    : cells;

  const { launch, overflow } = chatLaunchActions(entry, onOpenModelSelector, t);

  const menu: ModelLaunchAction[] = [];
  if (favoriteRef && onToggleFavoriteModel) {
    menu.push({
      id: "favourite",
      icon: isFavorite ? "star" : "starOutline",
      label: isFavorite
        ? t("myModels.action.unstarModel", { defaultValue: "Remove from favourites" })
        : t("myModels.action.starModel", { defaultValue: "Mark as favourite" }),
      onClick: () => onToggleFavoriteModel(favoriteRef),
    });
  }
  if (status.state === "installed" && source.canConvert && variant) {
    menu.push({
      id: "convert",
      icon: "convert",
      label: t("onlineModels.action.convertModel", { defaultValue: "Convert model" }),
      onClick: () => onPrepareCatalogConversion(variant),
    });
  }
  if (item && status.state === "installed" && item.path.toLowerCase().endsWith(".gguf")) {
    menu.push({
      id: "share",
      icon: "share",
      label: t("models.chat.share.action", { defaultValue: "Link to shared folder" }),
      onClick: () => void onLinkToSharedFolder(item.path, entry.repo ?? undefined),
    });
  }
  if (item) menu.push({ id: "reveal", icon: "reveal", label: fileRevealLabel, onClick: () => onRevealPath(item.path) });
  // A copy that is not complete goes as its own folder: by repository the complete copy in another model folder could go.
  const ownFolder = Boolean(item?.broken) && source.sourceKind === "HF cache";

  const actions = (
    <ModelDownloadControls
      status={status}
      name={entry.name}
      row={transferRepo || entry.id}
      canDownload={canDownload}
      // A paused or failed download goes on with its own files unless another size was picked since; a new one
      // takes the picked size.
      onDownload={() =>
        onDownloadModel(transferRepo, downloadFileFor(status.state, status.state === "available" ? picked : undefined, picked, download?.file))
      }
      onPause={() => onCancelModelDownload(transferRepo)}
      onCancel={() =>
        ownFolder && !download?.hadModel // a new version over a whole one: the download goes, not the folder
          ? void confirmAndDelete(entry, (folder) => onDeleteModelDownload(transferRepo, folder))
          : void confirmAndDeleteDownload(entry.name, download?.downloadedGb, () => onDeleteModelDownload(transferRepo))
      }
      onDeleteModel={item ? () => onDeleteModel(item) : undefined}
      launch={launch}
      overflow={overflow}
      menu={menu}
    />
  );

  const detail = () => (
    <>
      {source.kind === "library" && variant ? (
        <p className="muted-text">
          {t("models.chat.closestMatch", { defaultValue: "Closest catalog entry: {name}", name: variant.name })}
        </p>
      ) : null}
      {entry.note ? <p className="models-card__note">{entry.note}</p> : null}
      <ModelDetailList
        items={[
          entry.repo ? { label: t("models.detail.repo", { defaultValue: "Repository" }), value: <code>{entry.repo}</code> } : null,
          ...hubStatsItems(entry.repo),
          entry.releaseLabel ? { label: t("models.chat.detail.released", { defaultValue: "Released" }), value: entry.releaseLabel } : null,
          item ? { label: t("models.detail.localPath", { defaultValue: "On disk" }), value: <code>{item.path}</code> } : null,
          item?.directoryLabel
            ? { label: t("models.chat.detail.directory", { defaultValue: "Directory" }), value: item.directoryLabel }
            : null,
          item?.lastModified
            ? { label: t("models.chat.detail.modified", { defaultValue: "Modified" }), value: item.lastModified }
            : null,
          entry.fit
            ? {
                label: t("models.detail.fit", { defaultValue: "Fit on this machine" }),
                value: `${fitLabel(entry.fit, t)}${entry.fit.reason ? ` · ${entry.fit.reason}` : ""} (${
                  entry.fit.basis === "measured"
                    ? t("models.fit.measured", { defaultValue: "measured" })
                    : t("models.fit.estimated", { defaultValue: "estimated" })
                })`,
              }
            : null,
        ]}
      />
      {source.kind === "catalog" && family?.readme?.length ? (
        <div className="discover-readme">
          {family.readme.slice(0, 2).map((line, index) => (
            <p key={index}>{line}</p>
          ))}
        </div>
      ) : null}
      {search && hubRepo ? (
        <HubRepoPanel
          repo={hubRepo}
          link={entry.link ?? `https://huggingface.co/${hubRepo}`}
          model={hubModel}
          detail={search.hub.details[hubRepo]}
          picked={picked}
          onPick={search.hub.pick}
          onLoadDetail={search.hub.loadDetail}
          readme={search.hub.readmes[hubRepo]}
          onLoadReadme={search.hub.loadReadme}
          download={download ?? undefined}
          onDownload={onDownloadModel}
          onOpenExternalUrl={onOpenExternalUrl}
          extra={pasted ? <HubDirectLoad repo={hubRepo} /> : null}
        />
      ) : null}
      <div className="button-row">
        {source.kind === "catalog" && family ? (
          <button
            className="secondary-button"
            type="button"
            title={t("onlineModels.action.detailsTooltip", { defaultValue: "Show full details in a focused view" })}
            onClick={() => onOpenFamilyDetails(family.id)}
          >
            {t("onlineModels.action.details", { defaultValue: "Details" })}
          </button>
        ) : null}
        {entry.link ? (
          <button className="secondary-button" type="button" onClick={() => onOpenExternalUrl(entry.link as string)}>
            {t("onlineModels.action.openModelCardHF", { defaultValue: "Open model card on Hugging Face" })}
          </button>
        ) : null}
      </div>
    </>
  );

  const callouts =
    status.state === "failed" && download?.error ? (
      <div className="media-model-row-detail callout error">
        <p>{download.error}</p>
      </div>
    ) : null;

  return (
    <ModelCard
      entry={entry}
      status={status}
      subtitle={subtitle}
      badges={badges}
      notices={notices}
      cells={shownCells}
      actions={actions}
      detail={detail}
      expanded={isExpanded}
      onToggleExpanded={onToggleExpanded}
      callouts={callouts}
      bestFitTitle={t("models.chat.bestFitTitle", {
        defaultValue:
          "The pick in this family for this machine: the newest release that fits comfortably; among sizes released together, the largest that fits.",
      })}
    />
  );
}
