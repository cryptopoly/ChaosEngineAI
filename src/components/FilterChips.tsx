/**
 * The filters in use on a list page, as chips that each remove their filter (D0179, D0180). The Models
 * pages and the gallery toolbar both show them under their one toolbar row, so a filter set behind the
 * Filters button stays visible while the panel is closed. Renders nothing with no chip.
 */
import "./filterChips.css";

export interface FilterChip {
  id: string;
  /** "Format: GGUF". */
  label: string;
  onRemove: () => void;
}

export interface FilterChipsProps {
  chips: readonly FilterChip[];
  /** Accessible name of the row, e.g. "Filters in use". */
  label: string;
  /** Accessible name of one chip's button, e.g. "Remove filter Format: GGUF". */
  removeLabel: (chip: FilterChip) => string;
  /** Shown after the chips when given, e.g. "Clear filters". */
  clearLabel?: string;
  onClear?: () => void;
}

export function FilterChips({ chips, label, removeLabel, clearLabel, onClear }: FilterChipsProps) {
  if (chips.length === 0) return null;
  return (
    <div className="filter-chips" role="group" aria-label={label}>
      {chips.map((chip) => (
        <button
          key={chip.id}
          type="button"
          className="filter-chip"
          data-filter={chip.id}
          aria-label={removeLabel(chip)}
          title={removeLabel(chip)}
          onClick={chip.onRemove}
        >
          <span className="filter-chip__label">{chip.label}</span>
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" aria-hidden="true" focusable="false">
            <path d="M6 6l12 12" />
            <path d="M18 6 6 18" />
          </svg>
        </button>
      ))}
      {clearLabel && onClear ? (
        <button type="button" className="link-button filter-chips__clear" onClick={onClear}>
          {clearLabel}
        </button>
      ) : null}
    </div>
  );
}
