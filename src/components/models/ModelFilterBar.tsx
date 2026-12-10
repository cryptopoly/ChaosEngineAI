/**
 * The one toolbar row of a Models page (D0179): search, the Installed / Available switch, sort and a
 * Filters button. The area's own filters (capability, format, backend, acceleration, task, access) sit in
 * a panel the button opens; one that is not at its default shows under the row as a chip that removes it.
 */
import { useId, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { FilterChips, type FilterChip } from "../FilterChips";
import { MODEL_AVAILABILITY_FILTERS, type ModelAvailabilityFilter, type ModelEntry } from "./modelEntry";
import type { ModelBucketCounts } from "./modelStatus";
import type { ModelFilterGroup } from "./modelFilters";
import { modelBucketLabel } from "./ModelStatusChip";
import "./models.css";

export interface ModelFilterBarProps<E extends ModelEntry = ModelEntry> {
  search: {
    value: string;
    onChange: (value: string) => void;
    placeholder: string;
    label?: string;
  };
  availability: {
    value: ModelAvailabilityFilter;
    onChange: (value: ModelAvailabilityFilter) => void;
    counts: ModelBucketCounts;
  };
  groups?: ModelFilterGroup<E>[];
  sort?: {
    options: Array<{ id: string; label: string }>;
    value: string;
    onChange: (id: string) => void;
    label?: string;
  };
  hasActiveFilters: boolean;
  onClear: () => void;
  /** Extra controls at the end of the row. */
  extra?: ReactNode;
  /** Start with the filter panel open (tests). */
  defaultFiltersOpen?: boolean;
}

function visibleGroup<E extends ModelEntry>(group: ModelFilterGroup<E>): boolean {
  return !(group.hideBelow && group.options.length < group.hideBelow);
}

/** Downloading and Needs attention are offered only while a row is in them (or one is the current choice). */
const ALWAYS_SHOWN: readonly ModelAvailabilityFilter[] = ["all", "installed", "available"];

/** One labelled line of chips. Clicking the active one goes back to the default. */
function ChipGroup<E extends ModelEntry>({ group }: { group: ModelFilterGroup<E> }) {
  const toggle = group.toolbar === "toggle";
  const options = toggle ? group.options.filter((option) => option.value !== group.defaultValue) : group.options;
  return (
    <div className="models-chip-group" role="group" aria-label={group.label}>
      {toggle ? null : <span className="models-chip-group__label">{group.label}</span>}
      {options.map((option) => {
        const active = group.value === option.value;
        return (
          <button
            key={option.value}
            type="button"
            className={`models-chip${active ? " is-active" : ""}`}
            aria-pressed={active}
            title={option.title}
            style={option.color ? { ["--chip-color" as string]: option.color } : undefined}
            onClick={() => group.onChange(active ? group.defaultValue : option.value)}
          >
            {option.label}
            {option.count !== undefined ? <span className="models-chip__count">{option.count}</span> : null}
          </button>
        );
      })}
    </div>
  );
}

export function ModelFilterBar<E extends ModelEntry = ModelEntry>({
  search,
  availability,
  groups = [],
  sort,
  onClear,
  extra,
  defaultFiltersOpen = false,
}: ModelFilterBarProps<E>) {
  const { t } = useTranslation("library");
  const [open, setOpen] = useState(defaultFiltersOpen);
  const panelId = useId();
  const trigger = useRef<HTMLButtonElement>(null);
  const shownGroups = groups.filter(visibleGroup);
  const openGroups = shownGroups.filter((group) => group.toolbar);
  const panelGroups = shownGroups.filter((group) => !group.toolbar);
  const selectGroups = panelGroups.filter((group) => group.kind === "select");
  const chipGroups = panelGroups.filter((group) => group.kind === "chips");
  const searchLabel = search.label ?? t("models.filter.search", { defaultValue: "Search" });
  const sortLabel = sort?.label ?? t("models.filter.sortBy", { defaultValue: "Sort by" });
  const filtersLabel = t("models.filter.filters", { defaultValue: "Filters" });

  // Every group behind the button that narrows the list gets a chip, so nothing filters out of sight.
  const chips: FilterChip[] = groups
    .filter((group) => !group.toolbar && group.value !== group.defaultValue)
    .map((group) => {
      const option = group.options.find((candidate) => candidate.value === group.value);
      return {
        id: group.id,
        label: `${group.label}: ${option?.label ?? group.value}`,
        onRemove: () => group.onChange(group.defaultValue),
      };
    });

  return (
    <div className="models-filter-bar">
      <div className="models-toolbar">
        <input
          className="text-input models-toolbar__search"
          type="search"
          value={search.value}
          onChange={(event) => search.onChange(event.target.value)}
          placeholder={search.placeholder}
          aria-label={searchLabel}
          title={search.placeholder}
        />
        <div
          className="models-availability"
          role="group"
          aria-label={t("models.availability.label", { defaultValue: "Show" })}
        >
          {MODEL_AVAILABILITY_FILTERS.map((bucket) => {
            const active = availability.value === bucket;
            const count = availability.counts[bucket];
            if (!active && count === 0 && !ALWAYS_SHOWN.includes(bucket)) return null;
            return (
              <button
                key={bucket}
                type="button"
                className={`models-availability__option${active ? " is-active" : ""}${count === 0 && !active ? " is-empty" : ""}`}
                aria-pressed={active}
                data-bucket={bucket}
                onClick={() => availability.onChange(bucket)}
              >
                <span>{modelBucketLabel(bucket, t)}</span>
                <span className="models-availability__count">{count}</span>
              </button>
            );
          })}
        </div>
        {sort ? (
          <select
            className="text-input models-toolbar__sort"
            value={sort.value}
            aria-label={sortLabel}
            title={sortLabel}
            onChange={(event) => sort.onChange(event.target.value)}
          >
            {sort.options.map((option) => (
              <option key={option.id} value={option.id}>
                {option.label}
              </option>
            ))}
          </select>
        ) : null}
        {panelGroups.length > 0 ? (
          <button
            ref={trigger}
            type="button"
            className={`secondary-button models-toolbar__filters${open ? " is-open" : ""}`}
            aria-expanded={open}
            aria-controls={panelId}
            onClick={() => setOpen((value) => !value)}
          >
            {filtersLabel}
            {chips.length > 0 ? <span className="models-toolbar__count">{chips.length}</span> : null}
          </button>
        ) : null}
        {extra}
      </div>

      {openGroups.length > 0 ? (
        <div className="models-toolbar-chips">
          {openGroups.map((group) => (
            <ChipGroup key={group.id} group={group} />
          ))}
        </div>
      ) : null}

      {panelGroups.length > 0 ? (
        <div
          id={panelId}
          className="models-filter-panel"
          hidden={!open}
          role="group"
          aria-label={filtersLabel}
          onKeyDown={(event) => {
            if (event.key !== "Escape") return;
            setOpen(false);
            trigger.current?.focus();
          }}
        >
          {selectGroups.length > 0 ? (
            <div className="models-filter-panel__selects">
              {selectGroups.map((group) => (
                <label key={group.id}>
                  {group.label}
                  <select
                    className="text-input"
                    value={group.value}
                    onChange={(event) => group.onChange(event.target.value)}
                  >
                    {group.options.map((option) => (
                      <option key={option.value} value={option.value}>
                        {option.count !== undefined ? `${option.label} (${option.count})` : option.label}
                      </option>
                    ))}
                  </select>
                </label>
              ))}
            </div>
          ) : null}
          {chipGroups.map((group) => (
            <ChipGroup key={group.id} group={group} />
          ))}
        </div>
      ) : null}

      <FilterChips
        chips={chips}
        label={t("models.filter.active", { defaultValue: "Filters in use" })}
        removeLabel={(chip) => t("models.filter.remove", { defaultValue: "Remove filter {label}", label: chip.label })}
        clearLabel={t("models.filter.clear", { defaultValue: "Clear Filters" })}
        onClear={onClear}
      />
    </div>
  );
}
