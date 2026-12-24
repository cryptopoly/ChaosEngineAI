/**
 * Chat > Models: every language model in one list, on disk or not.
 *
 * Replaces OnlineModelsTab (Discover) + MyModelsTab (My Models), FU-129.
 * Built on the shared Models shell (``src/components/models``) like
 * Images > Models. The join of catalog and disk scan lives in
 * ``adapters/chat.ts`` (rule at the top of that file); this file puts the
 * table together. Rows are in ``ChatModelRow``, the catalogue filters in
 * ``chatFilters`` and the sort orders in ``chatSort``. While searching,
 * ``hub/`` adds the Hugging Face columns, orders, chips and rows to the
 * same table.
 */

import { useCallback, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { linkToSharedFolder, type DownloadStatus } from "../../api";
import type { LibraryItem, ModelFamily, ModelVariant } from "../../types";
import { ImportModelsPanel } from "../../components/ImportModelsPanel";
import {
  MODELS_ROW_GRID,
  ModelsPage,
  isVisibleOnHost,
  resolveModelStatus,
  type ModelAvailabilityFilter,
  type ModelRow,
  type ModelsPageColumn,
  type SortDir,
} from "../../components/models";
import {
  CHAT_MODELS_DEFAULT_SORT,
  buildChatEntries,
  chatEntryMatchesQuery,
  prepareChatJoin,
  type ChatAccelCompat,
  type ChatModelEntry,
  type ChatModelsSort,
  type HostLike,
} from "../../components/models/adapters/chat";
import type { HubSearchState } from "../../hooks/useHubSearch";
import { sizeLabel } from "../../utils";
import { hasDedicatedGpu } from "../dashboard/chatPick";
import { ChatModelRow, type ChatLaunchAction } from "./ChatModelRow";
import { LibraryScan, type LibraryScanProps } from "./LibraryScan";
import { useAskedModelRow } from "./openRow";
import { chatFilterGroups } from "./chatFilters";
import { chatSortOptions } from "./chatSort";
import { HUB_GRID, HUB_GRID_NARROW, useHubTable } from "./hub/useHubTable";

export { chatLaunchActions } from "./ChatModelRow";
export { chatSortOptions } from "./chatSort";


export interface ChatModelsPageProps {
  /** Every curated family (``workspace.featuredModels``); host gating is
   * per row, so a model on disk the host cannot run still shows. */
  families: ModelFamily[];
  /** The chat library (``isChatLibraryItem``). */
  library: LibraryItem[];
  activeDownloads: Record<string, DownloadStatus>;
  /** "Scan again", and the folders that cannot be opened now. */
  scan: Omit<LibraryScanProps, "library">;

  searchInput: string;
  onSearchInputChange: (value: string) => void;
  /** The Hugging Face side of the search. */
  hub: HubSearchState;

  capFilter: string | null;
  onCapFilterChange: (value: string | null) => void;
  formatFilter: string | null;
  onFormatFilterChange: (value: string | null) => void;
  accelFilter: string | null;
  onAccelFilterChange: (value: string | null) => void;
  backendFilter: string | null;
  onBackendFilterChange: (value: string | null) => void;
  sort: ChatModelsSort;
  sortDir: SortDir;
  onSortChange: (sort: ChatModelsSort, dir: SortDir) => void;
  availability: ModelAvailabilityFilter;
  onAvailabilityChange: (value: ModelAvailabilityFilter) => void;

  accelCompat: ChatAccelCompat;
  hostSystem?: HostLike;
  /** ``workspace.runtime.loadedModel``: marks its row "Loaded in memory". */
  loadedModel?: { ref?: string | null; path?: string | null; canonicalRepo?: string | null } | null;
  /** Free memory now; only for the fallback fit badge when the backend
   * sends no ``fit`` (R14). */
  availableMemoryGb?: number | null;
  enabledDirectoryCount: number;
  fileRevealLabel: string;
  favoriteModelRefs?: string[];
  onToggleFavoriteModel?: (ref: string) => void;
  /** While no chat model is on disk: the catalogue row Start here and Chat recommend to start with (FS-07). */
  firstModelId?: string | null;

  /** ``file`` picks one quant of a GGUF repo. */
  onDownloadModel: (repo: string, file?: string) => void;
  /** Pause. */
  onCancelModelDownload: (repo: string) => void;
  /** Cancel an in-flight download or delete a paused / failed one. */
  onDeleteModelDownload: (repo: string, path?: string) => void;
  /** Delete local files; the handler asks for confirmation. */
  onDeleteModel: (item: LibraryItem) => void;
  onPrepareCatalogConversion: (variant: ModelVariant) => void;
  onOpenModelSelector: (action: ChatLaunchAction, preselectedKey?: string) => void;
  /** The family Details window (App-level modal). */
  onOpenFamilyDetails: (familyId: string) => void;
  onOpenExternalUrl: (url: string) => void;
  onRevealPath: (path: string) => void;
}


export function ChatModelsPage({
  families,
  library,
  activeDownloads,
  scan,
  searchInput,
  onSearchInputChange,
  hub,
  capFilter,
  onCapFilterChange,
  formatFilter,
  onFormatFilterChange,
  accelFilter,
  onAccelFilterChange,
  backendFilter,
  onBackendFilterChange,
  sort,
  sortDir,
  onSortChange,
  availability,
  onAvailabilityChange,
  accelCompat,
  hostSystem,
  loadedModel,
  availableMemoryGb,
  enabledDirectoryCount,
  fileRevealLabel,
  favoriteModelRefs,
  onToggleFavoriteModel,
  firstModelId,
  onDownloadModel,
  onCancelModelDownload,
  onDeleteModelDownload,
  onDeleteModel,
  onPrepareCatalogConversion,
  onOpenModelSelector,
  onOpenFamilyDetails,
  onOpenExternalUrl,
  onRevealPath,
}: ChatModelsPageProps) {
  const { t } = useTranslation("library");
  useAskedModelRow();
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  const [shareNotice, setShareNotice] = useState<{ ok: boolean; text: string } | null>(null);

  const handleLinkToSharedFolder = useCallback(
    async (path: string, repo?: string) => {
      try {
        const result = await linkToSharedFolder({ path, repo });
        const where = `${result.shared.publisher}/${result.shared.model}`;
        setShareNotice({
          ok: true,
          text: result.shared.alreadyShared
            ? t("models.chat.share.already", { defaultValue: "Already in the shared models folder ({where}).", where })
            : t("models.chat.share.done", { defaultValue: "Linked into the shared models folder as {where}. No extra disk space used.", where }),
        });
      } catch (err) {
        setShareNotice({ ok: false, text: err instanceof Error ? err.message : String(err) });
      }
    },
    [t],
  );

  // The name match is the costly part; it only depends on the catalog
  // and the disk scan, not on download polling.
  const join = useMemo(() => prepareChatJoin(families, library), [families, library]);
  const entries = useMemo(
    () => buildChatEntries(families, library, activeDownloads, { host: hostSystem, loadedModel, join }),
    [families, library, activeDownloads, hostSystem, loadedModel, join],
  );
  const resolveStatus = useCallback(
    (entry: ChatModelEntry) => resolveModelStatus(entry, { download: entry.source.download }),
    [],
  );
  const favoriteSet = useMemo(() => new Set(favoriteModelRefs ?? []), [favoriteModelRefs]);
  const pinned = useCallback(
    (entry: ChatModelEntry) => Boolean(entry.source.favoriteRef && favoriteSet.has(entry.source.favoriteRef)),
    [favoriteSet],
  );
  const sortOptions = useMemo(() => chatSortOptions(t), [t]);

  // Chip options and counts come from the rows this host shows that
  // match the search, before the chip filters themselves.
  const searchMatched = useMemo(
    () =>
      entries.filter(
        (entry) => isVisibleOnHost(entry, resolveStatus(entry)) && chatEntryMatchesQuery(entry, searchInput),
      ),
    [entries, resolveStatus, searchInput],
  );

  const searching = searchInput.trim().length >= 2;
  const groups = chatFilterGroups({
    t,
    searchMatched,
    extraFormats: searching ? hub.results.map((model) => model.format).filter((format) => format !== "Other") : [],
    accelCompat,
    capFilter,
    onCapFilterChange,
    formatFilter,
    onFormatFilterChange,
    backendFilter,
    onBackendFilterChange,
    accelFilter,
    onAccelFilterChange,
  });

  const gpu = hasDedicatedGpu(hostSystem ?? {});
  const columns: ModelsPageColumn[] = [
    { id: "model", label: t("myModels.column.model", { defaultValue: "Model" }), sortId: "name" },
    { id: "format", label: t("myModels.column.format", { defaultValue: "Format" }), sortId: "format", detail: true },
    { id: "backend", label: t("myModels.column.backend", { defaultValue: "Backend" }), sortId: "backend", detail: true },
    { id: "size", label: t("myModels.column.size", { defaultValue: "Size" }), sortId: "size" },
    // The figure is the memory the fit verdict was judged on: GPU memory on a card with its own (FU-456).
    gpu
      ? { id: "ram", label: t("myModels.column.gpuMemory", { defaultValue: "GPU memory" }), sortId: "ram" }
      : { id: "ram", label: t("myModels.column.ram", { defaultValue: "RAM" }), sortId: "ram" },
    { id: "compressed", label: t("myModels.column.compressed", { defaultValue: "Compressed" }), sortId: "compressed", detail: true },
    { id: "context", label: t("myModels.column.context", { defaultValue: "Context" }), sortId: "context", detail: true },
    { id: "released", label: t("myModels.column.released", { defaultValue: "Released" }), sortId: "release", detail: true },
    { id: "status", label: t("myModels.column.status", { defaultValue: "Status" }), sortId: "status" },
  ];

  const libraryTotalSizeGb = library.reduce((sum, item) => sum + (item.path.startsWith("download://") ? 0 : item.sizeGb), 0);

  function toggleExpanded(id: string) {
    setExpanded((previous) => {
      const next = new Set(previous);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  const hubTable = useHubTable({
    active: searching,
    query: searchInput,
    hub,
    matched: searching ? searchMatched : [],
    library,
    families,
    activeDownloads,
    host: { appleSilicon: accelCompat.appleSilicon !== false, nvidia: Boolean(hostSystem?.gpuVramTotalGb) && accelCompat.appleSilicon === false },
    availability,
    formatFilter,
    catalogueOnly: Boolean(capFilter || backendFilter || accelFilter),
    expanded,
    onToggleExpanded: toggleExpanded,
    onOpenModelSelector,
    onDownload: onDownloadModel,
    onPause: onCancelModelDownload,
    onCancel: onDeleteModelDownload,
    onOpenExternalUrl,
  });

  function renderRow(row: ModelRow<ChatModelEntry>) {
    const { entry } = row;
    const favoriteRef = entry.source.kind === "download" ? null : entry.source.favoriteRef;
    return (
      <ChatModelRow
        key={entry.id}
        row={row}
        search={searching ? { hub } : null}
        expanded={expanded.has(entry.id)}
        onToggleExpanded={() => toggleExpanded(entry.id)}
        isFavorite={favoriteRef ? favoriteSet.has(favoriteRef) : false}
        onToggleFavoriteModel={onToggleFavoriteModel}
        startHere={Boolean(firstModelId) && entry.source.kind === "catalog" && entry.source.variant?.id === firstModelId}
        availableMemoryGb={availableMemoryGb}
        fileRevealLabel={fileRevealLabel}
        onLinkToSharedFolder={(path, repo) => void handleLinkToSharedFolder(path, repo)}
        onDownloadModel={onDownloadModel}
        onCancelModelDownload={onCancelModelDownload}
        onDeleteModelDownload={onDeleteModelDownload}
        onDeleteModel={onDeleteModel}
        onPrepareCatalogConversion={onPrepareCatalogConversion}
        onOpenModelSelector={onOpenModelSelector}
        onOpenFamilyDetails={onOpenFamilyDetails}
        onOpenExternalUrl={onOpenExternalUrl}
        onRevealPath={onRevealPath}
      />
    );
  }

  return (
    <ModelsPage<ChatModelEntry>
      className="chat-models-page"
      subtitle={(counts) => {
        // Nothing on disk is 0 GB, not "Unknown" (a word that also stayed English in every language).
        const size = libraryTotalSizeGb > 0 ? sizeLabel(libraryTotalSizeGb) : "0 GB";
        return searching && !hub.loading && !hub.error
          ? t("models.chat.subtitleSearch", {
              defaultValue:
                "{shown} of {total, plural, one {# model} other {# models}} here · {hub, plural, one {# repository} other {# repositories}} on Hugging Face · {installed} installed · {size} on disk",
              ...counts,
              hub: hubTable.hubCount,
              size,
            })
          : t("models.chat.subtitle", {
              defaultValue:
                "{shown} of {total, plural, one {# model} other {# models}} · {installed} installed · {size} on disk · {dirs, plural, one {# directory} other {# directories}}",
              ...counts,
              size,
              dirs: enabledDirectoryCount,
            });
      }}
      beforeList={
        <div className="chat-models-tools">
          {shareNotice ? (
            <div className={shareNotice.ok ? "callout" : "callout error"} role="status">
              <p>{shareNotice.text}</p>
            </div>
          ) : null}
          <LibraryScan library={library} {...scan} />
          <ImportModelsPanel />
        </div>
      }
      leadRows={searching ? hubTable.leadRows : undefined}
      tailRows={searching ? hubTable.tailRows : undefined}
      entries={entries}
      resolveStatus={resolveStatus}
      search={{
        value: searchInput,
        onChange: onSearchInputChange,
        placeholder: t("models.chat.searchPlaceholderHub", {
          defaultValue: "Search models here and on Hugging Face, or paste owner/repo or a huggingface.co link...",
        }),
      }}
      matches={chatEntryMatchesQuery}
      groups={searching ? [...hubTable.groups, ...groups] : groups}
      availability={availability}
      onAvailabilityChange={onAvailabilityChange}
      pinned={favoriteSet.size > 0 ? pinned : undefined}
      // While searching, the order is the Hub's: it is chosen there and not kept for the plain list.
      sortOptions={searching ? hubTable.sortOptions : sortOptions}
      sortId={searching ? hubTable.sortId : sort}
      sortDir={searching ? hubTable.sortDir : sortDir}
      defaultSortId={searching ? "best" : CHAT_MODELS_DEFAULT_SORT}
      onSortChange={(id, dir) => (searching ? hubTable.onSortChange(id) : onSortChange(id as ChatModelsSort, dir))}
      onClearFilters={() => {
        hub.setKind("all");
        hub.setRuns("all");
        onSearchInputChange("");
        onCapFilterChange(null);
        onFormatFilterChange(null);
        onBackendFilterChange(null);
        onAccelFilterChange(null);
      }}
      columns={searching ? hubTable.columns : columns}
      gridTemplate={searching ? HUB_GRID : MODELS_ROW_GRID}
      narrowGridTemplate={searching ? HUB_GRID_NARROW : undefined}
      renderRow={renderRow}
      emptyCatalog={t("models.chat.emptyCatalog", {
        defaultValue: "No chat models in the catalog or on disk yet. Check that the backend is running, or add model directories in Settings.",
      })}
      emptyByAvailability={{
        installed: t("myModels.empty", { defaultValue: "No models found. Add directories in Settings to scan for local models." }),
        downloading: t("models.chat.emptyDownloading", { defaultValue: "No chat model is downloading." }),
        attention: t("models.chat.emptyAttention", { defaultValue: "No chat model needs attention." }),
      }}
    />
  );
}
