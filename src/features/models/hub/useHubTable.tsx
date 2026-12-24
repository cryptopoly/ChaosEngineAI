/**
 * What the Chat Models table becomes while searching: its columns and sort
 * orders, the kind and "runs on this computer" filters, and the Hugging Face
 * section under the catalogue and installed rows. A repo that is already a
 * row there is not listed twice: that row gains the Hub's figures and the
 * size picker.
 */

import { useEffect, useMemo, useRef } from "react";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import type { DownloadStatus } from "../../../api";
import {
  resolveModelStatus,
  statusSortRank,
  type ModelAvailabilityFilter,
  type ModelFilterGroup,
  type ModelSortOption,
  type ModelsPageColumn,
  type SortDir,
} from "../../../components/models";
import { chatEntryNameMatches, findLibraryItemForRepo, type ChatModelEntry } from "../../../components/models/adapters/chat";
import type { HubSearchState } from "../../../hooks/useHubSearch";
import type { HubModel, HubSort, LibraryItem, ModelFamily } from "../../../types";
import { HubRow, type HubRowActions } from "./HubRow";
import { filterHubModels, hubLaunchKey, localKind, orderHubModels, type HubHost } from "./hubData";

/** Name, format, best size, downloads, likes, updated, status, action. */
// The status column fits the "Installed" word (CHAT-8); the action column fits Download or Chat and the menu (CHAT-6).
export const HUB_GRID = "minmax(0, 2.4fr) 88px minmax(150px, 1fr) 96px 62px 86px 104px 150px";
export const HUB_GRID_NARROW = "minmax(0, 1.6fr) 82px minmax(100px, 1fr) 84px 40px 76px 96px 144px";

const ALL = "all";

export interface HubTableInput extends HubRowActions {
  active: boolean;
  /** What is typed in the search field. */
  query: string;
  hub: HubSearchState;
  /** Catalogue and library rows that match the search. */
  matched: ChatModelEntry[];
  library: LibraryItem[];
  families: ModelFamily[];
  activeDownloads: Record<string, DownloadStatus>;
  host: HubHost;
  availability: ModelAvailabilityFilter;
  formatFilter: string | null;
  catalogueOnly: boolean;
  expanded: Set<string>;
  onToggleExpanded: (id: string) => void;
  onOpenModelSelector: (action: "chat" | "server" | "thread", preselectedKey?: string) => void;
}

export function hubSortOptions(
  t: TFunction<"library">,
  stats: ReadonlyMap<string, HubModel>,
  query: string,
): ModelSortOption<ChatModelEntry>[] {
  const of = (entry: ChatModelEntry) => stats.get(entry.repo.toLowerCase());
  const time = (value: string | null | undefined) => (value ? Date.parse(value) : null);
  const by = (
    id: HubSort,
    label: string,
    value: (entry: ChatModelEntry) => number | null | undefined,
    defaultDir: SortDir = "desc",
  ): ModelSortOption<ChatModelEntry> => ({
    id,
    label,
    defaultDir,
    summary: () => label.toLocaleLowerCase(),
    value: (row) => value(row.entry),
  });
  return [
    {
      id: "best",
      label: t("models.hub.sort.best", { defaultValue: "Best match" }),
      defaultDir: "asc",
      summary: () => t("models.hub.sort.best", { defaultValue: "Best match" }).toLocaleLowerCase(),
      // The search also reads descriptions; a model that is called what was typed comes first.
      compare: (a, b) =>
        Number(chatEntryNameMatches(b.entry, query)) - Number(chatEntryNameMatches(a.entry, query)) ||
        statusSortRank(a.status) - statusSortRank(b.status),
    },
    by("downloads", t("models.hub.sort.downloads", { defaultValue: "Most downloads" }), (entry) => of(entry)?.downloads),
    by("likes", t("models.hub.sort.likes", { defaultValue: "Most likes" }), (entry) => of(entry)?.likes),
    by("trending", t("models.hub.sort.trending", { defaultValue: "Trending" }), (entry) => of(entry)?.trendingScore),
    by("updated", t("models.hub.sort.updated", { defaultValue: "Recently updated" }), (entry) => time(of(entry)?.lastModified)),
    by("newest", t("models.hub.sort.newest", { defaultValue: "Newest" }), (entry) => time(of(entry)?.createdAt)),
    by("smallest", t("models.hub.sort.smallest", { defaultValue: "Smallest that fits" }), (entry) => entry.sizeGb, "asc"),
  ];
}

export function useHubTable(input: HubTableInput) {
  const { t } = useTranslation("library");
  const {
    active, query, hub, matched, library, families, activeDownloads, host, availability, formatFilter, catalogueOnly,
    expanded, onToggleExpanded, onOpenModelSelector, onDownload, onPause, onCancel, onOpenExternalUrl,
  } = input;

  const merged = useMemo(() => new Set(matched.map((entry) => entry.repo.toLowerCase()).filter(Boolean)), [matched]);
  // Catalogue rows missing from the results page get their figures from their own repository once it is read.
  const stats = useMemo(() => {
    const known = new Map<string, HubModel>();
    for (const detail of Object.values(hub.details)) {
      if (detail?.info) known.set(detail.repo.toLowerCase(), detail.info);
    }
    for (const model of hub.results) known.set(model.repo.toLowerCase(), model);
    return known;
  }, [hub.results, hub.details]);

  const isInstalled = (model: HubModel) => {
    const item = findLibraryItemForRepo(library, model.repo);
    if (item) return !item.broken;
    return Boolean(model.availableLocally || hub.details[model.repo]?.quants.some((quant) => quant.downloaded));
  };
  const stateOf = (model: HubModel) =>
    resolveModelStatus(
      { availableLocally: isInstalled(model), hasLocalData: false, installedByRuntime: false, loaded: false },
      { download: activeDownloads[model.repo] },
    ).bucket;

  const filter = {
    kind: hub.kind,
    runs: hub.runs,
    format: formatFilter,
    availability,
    catalogueOnly,
    merged,
  };
  const rows = active
    ? orderHubModels(filterHubModels(hub.results, filter, hub.details, host, stateOf), hub.sort, hub.details)
    : [];

  // "Smallest that fits" needs every result's sizes, not only the rows on screen.
  const { loadDetail, sort, results, details } = hub;
  useEffect(() => {
    if (active && sort === "smallest") results.forEach((model) => loadDetail(model.repo));
  }, [active, sort, results, loadDetail]);

  // A finished download changes what is on disk: read that repo's sizes again, once.
  const refreshed = useRef(new Set<string>());
  useEffect(() => {
    for (const [repo, download] of Object.entries(activeDownloads)) {
      const key = `${repo} ${download.file ?? ""}`;
      if (download.state !== "completed") refreshed.current.delete(key);
      else if (details[repo] && !refreshed.current.has(key)) {
        refreshed.current.add(key);
        loadDetail(repo, true);
      }
    }
  }, [activeDownloads, details, loadDetail]);

  const kindOf = (entry: ChatModelEntry) =>
    stats.get(entry.repo.toLowerCase())?.kind ?? localKind(entry.name, entry.source.displayFormat);
  const catalogueRuns = (entry: ChatModelEntry) => entry.hostCompatible && entry.fit?.status !== "wont-fit";

  // Chip counts cover both halves of the table, before these two filters.
  const unfiltered = filterHubModels(hub.results, { ...filter, kind: ALL, runs: ALL }, hub.details, host, stateOf);
  const kinds = [...matched.map(kindOf), ...unfiltered.map((model) => model.kind)];
  const kindOptions = [
    ["quantized", t("models.hub.kind.quantized", { defaultValue: "Quantized" })],
    ["uncensored", t("models.hub.kind.uncensored", { defaultValue: "Uncensored" })],
    ["finetune", t("models.hub.kind.finetune", { defaultValue: "Fine-tune" })],
    ["original", t("models.hub.kind.original", { defaultValue: "Original" })],
    ["adapter", t("models.hub.kind.adapter", { defaultValue: "Adapters and drafts" })],
  ] as const;
  const groups: ModelFilterGroup<ChatModelEntry>[] = [
    {
      id: "kind",
      label: t("models.hub.filter.kind", { defaultValue: "Kind" }),
      kind: "chips",
      toolbar: "chips",
      value: hub.kind,
      defaultValue: ALL,
      options: [
        { value: ALL, label: t("onlineModels.filter.all", { defaultValue: "All" }), count: kinds.length },
        ...kindOptions
          .map(([value, label]) => ({ value, label, count: kinds.filter((kind) => kind === value).length }))
          .filter((option) => option.count > 0 || option.value === hub.kind),
      ],
      onChange: hub.setKind,
      predicate: (entry, value) => kindOf(entry) === value,
    },
    {
      id: "runs",
      label: t("models.hub.filter.runs", { defaultValue: "Hardware" }),
      kind: "chips",
      toolbar: "toggle",
      value: hub.runs,
      defaultValue: ALL,
      options: [
        { value: ALL, label: t("models.hub.filter.anyHardware", { defaultValue: "Any" }) },
        { value: "runs", label: t("models.hub.filter.runsHere", { defaultValue: "Runs on this computer" }) },
      ],
      onChange: hub.setRuns,
      predicate: (entry) => catalogueRuns(entry),
    },
  ];

  const columns: ModelsPageColumn[] = [
    { id: "model", label: t("myModels.column.model", { defaultValue: "Model" }) },
    { id: "format", label: t("myModels.column.format", { defaultValue: "Format" }) },
    { id: "best", label: t("models.hub.column.bestShort", { defaultValue: "Best size" }), sortId: "smallest" },
    { id: "downloads", label: t("models.hub.column.downloads", { defaultValue: "Downloads" }), sortId: "downloads" },
    { id: "likes", label: t("models.hub.column.likes", { defaultValue: "Likes" }), sortId: "likes" },
    { id: "updated", label: t("models.hub.column.updated", { defaultValue: "Updated" }), sortId: "updated" },
    { id: "backend", label: t("myModels.column.backend", { defaultValue: "Backend" }), detail: true },
    { id: "compressed", label: t("myModels.column.compressed", { defaultValue: "Compressed" }), detail: true },
    { id: "context", label: t("myModels.column.context", { defaultValue: "Context" }), detail: true },
    { id: "released", label: t("myModels.column.released", { defaultValue: "Released" }), detail: true },
    { id: "status", label: "" },
  ];

  const sortOptions = useMemo(() => hubSortOptions(t, stats, query), [t, stats, query]);

  const leadRows = (
    <div className="hub-section" data-testid="hub-section-local">
      <span>{t("models.hub.section.local", { defaultValue: "On this computer and in the catalogue" })}</span>
    </div>
  );

  const searching = hub.loading || (active && hub.query === "" && !hub.error);
  const tailRows = !active ? null : (
    <>
      <div className="hub-section" data-testid="hub-section-hub">
        <span>{t("models.hub.section.hub", { defaultValue: "Hugging Face" })}</span>
        <small>
          {hub.error && rows.length === 0
            ? null
            : searching
            ? t("models.hub.searching", { defaultValue: "Searching..." })
            : catalogueOnly
              ? t("models.hub.catalogueOnly", {
                  defaultValue: "Hidden while a capability, backend or acceleration filter is on: Hugging Face does not say which repositories have them.",
                })
              : t("models.hub.repoCount", { defaultValue: "{count, plural, one {# repository} other {# repositories}}", count: rows.length })}
        </small>
      </div>
      {hub.error ? (
        <div className="hub-notice callout quiet" role="status">
          <p>{hub.error.message}</p>
          <p className="muted-text">{t("models.hub.localStill", { defaultValue: "Installed and catalogue models are still listed above." })}</p>
          <button type="button" className="secondary-button" onClick={hub.retry}>
            {t("models.hub.retry", { defaultValue: "Try again" })}
          </button>
        </div>
      ) : null}
      {rows.map((model) => {
        const item = findLibraryItemForRepo(library, model.repo);
        const key = item ? `library:${item.path}` : hubLaunchKey(model, library, families);
        const id = `hub:${model.repo}`;
        return (
          <HubRow
            key={model.repo}
            model={model}
            hub={hub}
            download={activeDownloads[model.repo]}
            installed={isInstalled(model)}
            launch={{
              id: "thread",
              icon: "chat",
              label: t("models.chat.newThread", { defaultValue: "Chat in a new thread" }),
              shortLabel: t("models.chat.newThreadShort", { defaultValue: "Chat" }),
              onClick: () => onOpenModelSelector("thread", key),
            }}
            overflow={[
              {
                id: "chat",
                icon: "chat",
                label: t("models.chat.useInThisChat", { defaultValue: "Use in this chat" }),
                onClick: () => onOpenModelSelector("chat", key),
              },
              {
                id: "server",
                icon: "server",
                label: t("onlineModels.action.loadForServer", { defaultValue: "Load for server" }),
                onClick: () => onOpenModelSelector("server", key),
              },
            ]}
            // A pasted repo opens by itself; the toggle then closes it.
            expanded={hub.exact ? !expanded.has(id) : expanded.has(id)}
            onToggle={() => onToggleExpanded(id)}
            onDownload={onDownload}
            onPause={onPause}
            onCancel={onCancel}
            onOpenExternalUrl={onOpenExternalUrl}
          />
        );
      })}
      {!searching && !hub.error && !catalogueOnly && rows.length === 0 ? (
        <p className="hub-notice muted-text">
          {hub.results.length > 0
            ? t("models.hub.nothingLeft", { defaultValue: "No other Hugging Face result passes the current filters." })
            : hub.leftOut > 0
              ? t("models.hub.noneFits", {
                  defaultValue: "{count, plural, one {# repository} other {# repositories}} read so far, none of them a language model with every word of this search.",
                  count: hub.leftOut,
                })
              : t("models.hub.nothing", { defaultValue: "Hugging Face has no language model for this search." })}
        </p>
      ) : null}
      {hub.hasMore && !catalogueOnly ? (
        <div className="hub-notice">
          <button type="button" className="secondary-button" disabled={hub.loadingMore} onClick={hub.loadMore}>
            {hub.loadingMore
              ? t("models.hub.searching", { defaultValue: "Searching..." })
              : t("models.hub.more", { defaultValue: "Show more from Hugging Face" })}
          </button>
        </div>
      ) : null}
    </>
  );

  return {
    hubCount: rows.length,
    columns,
    sortOptions,
    groups,
    leadRows,
    tailRows,
    sortId: hub.sort,
    sortDir: (hub.sort === "best" || hub.sort === "smallest" ? "asc" : "desc") as SortDir,
    onSortChange: (id: string) => hub.setSort(id as HubSort),
  };
}
