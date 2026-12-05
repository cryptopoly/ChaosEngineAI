/**
 * The one toolbar of the four libraries (Image Gallery, Video Gallery, Music Library and Voice Library;
 * D0180): search, a Filters button, sort and the grid or list switch in one row. The filters sit in a
 * panel the button opens; a filter that is not at its default shows under the row as a chip that removes
 * it, so a closed panel never hides what narrows the list. Each library passes its own filter controls.
 */
import { useId, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { FilterChips, type FilterChip } from "../FilterChips";
import "./gallery.css";

export type GalleryLayout = "grid" | "list";

export interface GalleryToolbarProps {
  search?: { value: string; onChange: (value: string) => void; placeholder: string };
  /** The library's filter controls (labelled selects, the Project filter), shown while the panel is open. */
  filters?: ReactNode;
  /** One chip per filter that is not at its default. */
  chips?: readonly FilterChip[];
  /** Puts every filter back; offered beside the chips. */
  onClearFilters?: () => void;
  sort?: { value: string; options: ReadonlyArray<{ value: string; label: string }>; onChange: (value: string) => void };
  layout: GalleryLayout;
  onLayoutChange: (layout: GalleryLayout) => void;
  /** View switches and bulk actions at the end of the row (Auto-Play, Delete selected). */
  extra?: ReactNode;
  /** Start with the filter panel open (tests). */
  defaultFiltersOpen?: boolean;
}

export function GalleryToolbar({
  search,
  filters,
  chips = [],
  onClearFilters,
  sort,
  layout,
  onLayoutChange,
  extra,
  defaultFiltersOpen = false,
}: GalleryToolbarProps) {
  const { t } = useTranslation("studio");
  const [open, setOpen] = useState(defaultFiltersOpen);
  const panelId = useId();
  const trigger = useRef<HTMLButtonElement>(null);
  const filtersLabel = t("galleryProject.toolbar.filters", { defaultValue: "Filters" });

  return (
    <div className="gallery-toolbar">
      <div className="gallery-toolbar__row">
        {search ? (
          <input
            type="search"
            className="text-input gallery-toolbar__search"
            value={search.value}
            placeholder={search.placeholder}
            aria-label={search.placeholder}
            onChange={(event) => search.onChange(event.target.value)}
          />
        ) : null}
        {filters ? (
          <button
            ref={trigger}
            type="button"
            className={`secondary-button gallery-toolbar__filters-button${open ? " is-open" : ""}`}
            aria-expanded={open}
            aria-controls={panelId}
            onClick={() => setOpen((value) => !value)}
          >
            {filtersLabel}
            {chips.length > 0 ? <span className="gallery-toolbar__count">{chips.length}</span> : null}
          </button>
        ) : null}
        {sort ? (
          <select
            className="text-input gallery-toolbar__sort"
            value={sort.value}
            aria-label={t("galleryProject.toolbar.sort", { defaultValue: "Sort" })}
            onChange={(event) => sort.onChange(event.target.value)}
          >
            {sort.options.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        ) : null}
        <div className="segmented gallery-toolbar__layout" role="group" aria-label={t("galleryProject.toolbar.layout", { defaultValue: "Layout" })}>
          {(["grid", "list"] as const).map((mode) => (
            <button
              key={mode}
              type="button"
              className={`segment${layout === mode ? " active" : ""}`}
              aria-pressed={layout === mode}
              onClick={() => onLayoutChange(mode)}
            >
              {mode === "grid"
                ? t("galleryProject.toolbar.grid", { defaultValue: "Grid" })
                : t("galleryProject.toolbar.list", { defaultValue: "List" })}
            </button>
          ))}
        </div>
        {extra}
      </div>
      {filters ? (
        <div
          id={panelId}
          className="gallery-toolbar__filters"
          hidden={!open}
          role="group"
          aria-label={filtersLabel}
          onKeyDown={(event) => {
            // The Project list handles its own Escape; one pressed anywhere else in the panel closes the panel.
            if (event.key !== "Escape" || event.defaultPrevented) return;
            setOpen(false);
            trigger.current?.focus();
          }}
        >
          {filters}
        </div>
      ) : null}
      <FilterChips
        chips={chips}
        label={t("galleryProject.toolbar.active", { defaultValue: "Filters in use" })}
        removeLabel={(chip) => t("galleryProject.toolbar.remove", { defaultValue: "Remove filter {label}", label: chip.label })}
        clearLabel={onClearFilters ? t("galleryProject.toolbar.clear", { defaultValue: "Clear filters" }) : undefined}
        onClear={onClearFilters}
      />
    </div>
  );
}
