import { useMemo, type CSSProperties, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { Panel } from "../Panel";
import { PageHeaderActions } from "../PageHeaderActions";
import type { ModelAvailabilityFilter, ModelEntry } from "./modelEntry";
import type { ResolvedModelStatus } from "./modelStatus";
import {
  buildModelRows,
  hasActiveModelFilters,
  type ModelFilterGroup,
  type ModelRow,
  type ModelSortOption,
  type SortDir,
} from "./modelFilters";
import { ModelFilterBar } from "./ModelFilterBar";
import { modelBucketLabel } from "./ModelStatusChip";
import { ModelsTableContext, type ModelsTableLayout } from "./modelsTableContext";

export interface ModelsPageColumn {
  id: string;
  label: string;
  /** Clicking the header sorts by this sort option id. */
  sortId?: string;
  /** Shown in the expanded row under its label instead of as a column (D0179). The sort select
   * still offers its sort. */
  detail?: boolean;
}


/** The row of every Models page: name, size, memory and fit, status, action. */
export const MODELS_ROW_GRID = "minmax(0, 2.6fr) minmax(72px, 0.6fr) minmax(128px, 1fr) minmax(96px, 0.7fr) 176px";

/** The numbers behind the default subtitle. */
export interface ModelsPageCounts {
  shown: number;
  total: number;
  installed: number;
}

export interface ModelsPageProps<E extends ModelEntry> {
  /** Extra class on the page root ("image-models-page"...). */
  className?: string;
  /** A section title (Voice Models' speech list). A whole page leaves it out: the workspace header names the page. */
  title?: string;
  /** Default: "{shown} of {total} models · {installed} installed", where
   * total counts the rows this machine can show before any filter. A
   * function receives those counts, to add to them (chat adds disk use). */
  subtitle?: string | ((counts: ModelsPageCounts) => string);
  /** Page buttons (Open Studio...): in the workspace header, or in the section's own header when it has a ``title``. */
  headerActions?: ReactNode;
  /** Short text under the header. */
  intro?: ReactNode;
  /** Between the filter bar and the table (install banners, Hub results). */
  beforeList?: ReactNode;
  /** After the table (Run from Hugging Face, Import panels). */
  afterList?: ReactNode;

  /** Every row of the area; rows the host cannot run are dropped by the
   * shell unless something of them is on disk. */
  entries: E[];
  resolveStatus: (entry: E) => ResolvedModelStatus;

  search: { value: string; onChange: (value: string) => void; placeholder: string };
  /** When given, the shell filters by search; otherwise ``entries`` is
   * already filtered by the area. */
  matches?: (entry: E, query: string) => boolean;
  groups?: ModelFilterGroup<E>[];
  availability: ModelAvailabilityFilter;
  onAvailabilityChange: (value: ModelAvailabilityFilter) => void;

  /** Rows kept above the others whatever the sort (chat favourites). */
  pinned?: (entry: E) => boolean;

  sortOptions: ModelSortOption<E>[];
  sortId: string;
  sortDir: SortDir;
  defaultSortId: string;
  onSortChange: (id: string, dir: SortDir) => void;
  /** Reset the area's own filters (search, groups); the shell resets
   * availability and sort itself. */
  onClearFilters: () => void;

  columns: ModelsPageColumn[];
  /** CSS grid template for name + columns + status + actions. */
  gridTemplate?: string;
  /** Template used in a window narrower than 1440 px, with the (1-based) columns in
   * ``narrowHide`` left out so the table fits without scrolling sideways. */
  narrowGridTemplate?: string;
  narrowHide?: readonly number[];
  renderRow: (row: ModelRow<E>) => ReactNode;
  /** Inside the table, above the rows (a section heading); left out when no row passes. */
  leadRows?: ReactNode;
  /** Inside the table, after the rows: more of the same table from somewhere else (Hugging Face).
   * The table shows for these even when no row of the area passes. */
  tailRows?: ReactNode;

  /** Text for an empty catalog. */
  emptyCatalog?: ReactNode;
  /** Text when the availability filter leaves nothing (keyed by bucket). */
  emptyByAvailability?: Partial<Record<ModelAvailabilityFilter, ReactNode>>;
  /** Text when search and filters leave nothing. Default: a generic
   * "no models match" line. */
  emptyFilters?: ReactNode;
}

function sortIndicator(active: boolean, dir: SortDir): string {
  if (!active) return "";
  return dir === "asc" ? " ▲" : " ▼";
}

export function ModelsPage<E extends ModelEntry>(props: ModelsPageProps<E>) {
  const { t } = useTranslation("library");
  const {
    className,
    title,
    subtitle,
    headerActions,
    intro,
    beforeList,
    afterList,
    entries,
    resolveStatus,
    search,
    matches,
    groups,
    availability,
    onAvailabilityChange,
    pinned,
    sortOptions,
    sortId,
    sortDir,
    defaultSortId,
    onSortChange,
    onClearFilters,
    columns,
    gridTemplate,
    narrowGridTemplate,
    narrowHide,
    renderRow,
    leadRows,
    tailRows,
    emptyCatalog,
    emptyByAvailability,
    emptyFilters,
  } = props;

  const sort = sortOptions.find((option) => option.id === sortId) ?? null;
  const defaultSort = sortOptions.find((option) => option.id === defaultSortId) ?? null;

  const { rows, counts, hostVisibleCount } = useMemo(
    () =>
      buildModelRows({
        entries,
        resolveStatus,
        query: matches ? search.value : "",
        matches,
        groups,
        availability,
        sort,
        sortDir,
        pinned,
      }),
    [entries, resolveStatus, matches, search.value, groups, availability, sort, sortDir, pinned],
  );

  const hasActiveFilters = hasActiveModelFilters({
    query: search.value,
    groups,
    availability,
    sortId,
    defaultSortId,
    sortDir,
    defaultSortDir: defaultSort?.defaultDir,
  });

  function clearAll() {
    onClearFilters();
    onAvailabilityChange("all");
    if (defaultSort) onSortChange(defaultSort.id, defaultSort.defaultDir);
  }

  function applyHeaderSort(nextId: string) {
    const option = sortOptions.find((candidate) => candidate.id === nextId);
    if (!option) return;
    if (nextId === sortId) onSortChange(nextId, sortDir === "asc" ? "desc" : "asc");
    else onSortChange(nextId, option.defaultDir);
  }

  const sortLabel = sort ? (sort.summary ? sort.summary(sortDir) : sort.label) : "";

  const pageCounts: ModelsPageCounts = { shown: rows.length, total: hostVisibleCount, installed: counts.installed };
  const subtitleText =
    typeof subtitle === "function"
      ? subtitle(pageCounts)
      : subtitle ??
        t("models.subtitle", {
          defaultValue: "{shown} of {total, plural, one {# model} other {# models}} · {installed} installed",
          ...pageCounts,
        });
  // The line also says how the rows are ordered, so a sort picked from a column header is readable.
  const subtitleLine = sortLabel ? `${subtitleText} · ${sortLabel}` : subtitleText;
  const rowColumns = columns.filter((column) => !column.detail);
  const layout = useMemo<ModelsTableLayout>(
    () => ({
      // ``cells`` follow the columns after the name, so column k is cell k - 1.
      detailCells: columns.flatMap((column, index) => (column.detail && index > 0 ? [{ index: index - 1, label: column.label }] : [])),
    }),
    [columns],
  );

  const gridStyle = gridTemplate
    ? ({
        ["--media-model-grid-columns" as string]: gridTemplate,
        ...(narrowGridTemplate ? { ["--media-model-grid-columns-narrow" as string]: narrowGridTemplate } : {}),
      } as CSSProperties)
    : undefined;

  let body: ReactNode;
  if (rows.length > 0 || tailRows) {
    body = (
      <div
        className="media-model-table models-table"
        style={gridStyle}
        data-narrow-hide={narrowHide && narrowHide.length > 0 ? narrowHide.join(" ") : undefined}
      >
        <div className="media-model-head" role="row">
          {rowColumns.map((column) =>
            column.sortId ? (
              <button
                key={column.id}
                className="sort-header"
                type="button"
                aria-sort={column.sortId === sortId ? (sortDir === "asc" ? "ascending" : "descending") : undefined}
                onClick={() => applyHeaderSort(column.sortId as string)}
              >
                {column.label}
                {sortIndicator(column.sortId === sortId, sortDir)}
              </button>
            ) : (
              <span key={column.id} className="sort-header">
                {column.label}
              </span>
            ),
          )}
          <span className="sort-header" />
        </div>
        <ModelsTableContext.Provider value={layout}>
          <div className="media-model-rows">
            {rows.length > 0 ? leadRows : null}
            {rows.map((row) => renderRow(row))}
            {tailRows}
          </div>
        </ModelsTableContext.Provider>
      </div>
    );
  } else {
    const catalogEmpty = hostVisibleCount === 0;
    const availabilityOnly = !catalogEmpty && availability !== "all" && counts.all > 0;
    // The area's own sentence ("No video models installed yet") is only
    // true when nothing else narrows the list; with a search or a group
    // filter on, say the filters hide them.
    const otherFiltersActive =
      search.value.trim().length > 0 || (groups ?? []).some((group) => group.value !== group.defaultValue);
    const message = catalogEmpty
      ? emptyCatalog ?? t("models.empty.catalog", { defaultValue: "No models in the catalog yet." })
      : availabilityOnly
        ? (otherFiltersActive ? undefined : emptyByAvailability?.[availability]) ??
          t("models.empty.availability", {
            defaultValue: "No {bucket} models under the current filters.",
            bucket: modelBucketLabel(availability, t).toLowerCase(),
          })
        : emptyFilters ??
          t("models.empty.filters", { defaultValue: "No models match the current filters. Try broadening the filters or search terms." });
    body = (
      <div className="empty-state image-empty-state models-empty">
        <p>{message}</p>
        <div className="button-row">
          {availabilityOnly && availability !== "available" ? (
            <button className="secondary-button" type="button" onClick={() => onAvailabilityChange("available")}>
              {t("models.empty.showAvailable", { defaultValue: "Show available models" })}
            </button>
          ) : null}
          {hasActiveFilters ? (
            <button className="secondary-button" type="button" onClick={clearAll}>
              {t("models.filter.clear", { defaultValue: "Clear Filters" })}
            </button>
          ) : null}
        </div>
      </div>
    );
  }

  return (
    <div className={`models-page${className ? ` ${className}` : ""}`}>
      {headerActions && !title ? <PageHeaderActions>{headerActions}</PageHeaderActions> : null}
      <Panel title={title} subtitle={subtitleLine} actions={title ? headerActions : undefined} className="models-page__panel">
        {intro ? <div className="models-page__intro">{intro}</div> : null}
        <ModelFilterBar
          search={search}
          availability={{ value: availability, onChange: onAvailabilityChange, counts }}
          groups={groups}
          sort={{
            options: sortOptions.map((option) => ({ id: option.id, label: option.label })),
            value: sortId,
            onChange: (id) => {
              const option = sortOptions.find((candidate) => candidate.id === id);
              onSortChange(id, option?.defaultDir ?? "desc");
            },
          }}
          hasActiveFilters={hasActiveFilters}
          onClear={clearAll}
        />
      </Panel>
      {beforeList}
      {body}
      {afterList}
    </div>
  );
}
