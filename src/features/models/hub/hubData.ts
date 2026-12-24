/**
 * Pure rules of the Hugging Face rows on Chat Models: figures as text, what
 * a repo can run on, which rows a filter keeps and in what order.
 */

import { readFit, type Fit, type ModelAvailabilityFilter } from "../../../components/models";
import { findLibraryItemForRepo } from "../../../components/models/adapters/chat";
import type { HubKind, HubModel, HubQuant, HubRepoDetail, HubSort, LibraryItem, ModelFamily } from "../../../types";

export interface HubHost {
  appleSilicon: boolean;
  nvidia: boolean;
}

/** Launch modal preset for a Hub row (R3): the library item that is this repo, else the catalogue variant with
 * this repo; ``undefined`` when neither exists (the modal then offers the loaded model). */
export function hubLaunchKey(model: Pick<HubModel, "repo">, library: LibraryItem[], families: ModelFamily[]): string | undefined {
  const item = findLibraryItemForRepo(library, model.repo);
  if (item) return `library:${item.path}`;
  const target = model.repo.toLowerCase();
  for (const family of families) {
    const variant = family.variants.find((candidate) => candidate.repo.toLowerCase() === target);
    if (variant) return `catalog:${variant.id}`;
  }
  return undefined;
}

export function formatCount(value: number, locale: string): string {
  return new Intl.NumberFormat(locale, { notation: "compact", maximumFractionDigits: 1 }).format(value);
}

/** "3 days ago" in the interface language. */
export function relativeAge(iso: string | null | undefined, locale: string, now = Date.now()): string {
  const then = Date.parse(iso ?? "");
  if (!Number.isFinite(then)) return "–";
  const format = new Intl.RelativeTimeFormat(locale, { numeric: "auto", style: "short" });
  const seconds = Math.max(0, (now - then) / 1000);
  if (seconds < 3600) return format.format(-Math.floor(seconds / 60), "minute");
  if (seconds < 86400) return format.format(-Math.floor(seconds / 3600), "hour");
  if (seconds < 86400 * 31) return format.format(-Math.floor(seconds / 86400), "day");
  if (seconds < 86400 * 730) return format.format(-Math.floor(seconds / (86400 * 30.4)), "month");
  return format.format(-Math.floor(seconds / (86400 * 365)), "year");
}

/** Decimal GB, as the Hub and the catalogue count. */
export function gbText(bytes: number): string {
  const gb = bytes / 1e9;
  return `${gb >= 100 ? gb.toFixed(0) : gb >= 1 ? gb.toFixed(1) : gb.toFixed(2)} GB`;
}

/** The kind of a catalogue or library row that matches no Hub result. */
export function localKind(name: string, format: string): HubKind {
  if (/uncensor|abliterat|heretic|decensor/i.test(name)) return "uncensored";
  return /gguf|mlx/i.test(format) ? "quantized" : "original";
}

/** The quant the row's button downloads: the picked one, else the saved one, else the best. */
export function chosenQuant(detail: HubRepoDetail | null | undefined, picked: string | undefined): HubQuant | null {
  if (!detail) return null;
  const wanted = [picked, detail.picked, detail.best];
  for (const file of wanted) {
    const found = file ? detail.quants.find((quant) => quant.file === file) : undefined;
    if (found) return found;
  }
  return detail.quants[0] ?? null;
}

/** The file a row's Download button sends. A paused or failed download goes on with its own files (``undefined``:
 * the backend reads the saved pick), unless another size was picked since, which then starts instead. */
export function downloadFileFor(
  state: string,
  file: string | undefined,
  picked: string | undefined,
  downloading: string | undefined,
): string | undefined {
  if (state !== "paused" && state !== "failed") return file;
  return picked && picked !== downloading ? picked : undefined;
}

export function rowFit(detail: HubRepoDetail | null | undefined, quant: HubQuant | null): Fit | null {
  if (quant) return readFit(quant.fit);
  return readFit(detail?.whole?.fit);
}

/** Size of the smallest download of this repo that runs here, or null (unknown or none). */
export function smallestFitBytes(detail: HubRepoDetail | null | undefined): number | null {
  if (!detail) return null;
  const sizes = detail.quants
    .filter((quant) => ["fits", "tight"].includes(readFit(quant.fit)?.status ?? ""))
    .map((quant) => quant.bytes);
  if (sizes.length > 0) return Math.min(...sizes);
  const whole = detail.whole;
  return whole && ["fits", "tight"].includes(readFit(whole.fit)?.status ?? "") ? whole.bytes : null;
}

/** Whether this machine can run the repo: its format first, then, once its sizes are known, their fit. */
export function runsHere(model: HubModel, detail: HubRepoDetail | null | undefined, host: HubHost): boolean {
  if (model.format === "MLX" && !host.appleSilicon) return false;
  // On a Mac the MLX engine loads many of these; which ones the repository's own answer says.
  if (model.format === "Transformers" && !host.nvidia && !host.appleSilicon) return false;
  if (model.format === "Other") return false;
  if (!detail || detail.error) return true;
  if (detail.quants.length === 0 && !detail.whole) return false;
  return smallestFitBytes(detail) !== null;
}

export interface HubRowFilter {
  kind: string;
  runs: string;
  format: string | null;
  availability: ModelAvailabilityFilter;
  /** A catalogue-only filter (capability, backend, acceleration) is on: Hub results carry no such facts. */
  catalogueOnly: boolean;
  /** Repos already shown as a catalogue or library row. */
  merged: ReadonlySet<string>;
}

export function filterHubModels(
  models: HubModel[],
  filter: HubRowFilter,
  details: Record<string, HubRepoDetail | null>,
  host: HubHost,
  stateOf: (model: HubModel) => ModelAvailabilityFilter,
): HubModel[] {
  if (filter.catalogueOnly) return [];
  return models.filter((model) => {
    if (filter.merged.has(model.repo.toLowerCase())) return false;
    if (filter.kind !== "all" && model.kind !== filter.kind) return false;
    if (filter.format && model.format !== filter.format) return false;
    if (filter.runs === "runs" && !runsHere(model, details[model.repo], host)) return false;
    return filter.availability === "all" || stateOf(model) === filter.availability;
  });
}

/** The size the row shows when it runs here, else null: the figure "smallest that fits" orders by. */
function shownFitBytes(detail: HubRepoDetail | null | undefined): number | null {
  const quant = chosenQuant(detail, undefined);
  const fit = rowFit(detail, quant);
  if (fit?.status !== "fits" && fit?.status !== "tight") return smallestFitBytes(detail);
  return quant?.bytes ?? detail?.whole?.bytes ?? null;
}

/** The Hub already ordered the results; only "smallest that fits" is ordered here (unknown sizes last). */
export function orderHubModels(
  models: HubModel[],
  sort: HubSort,
  details: Record<string, HubRepoDetail | null>,
): HubModel[] {
  if (sort !== "smallest") return models;
  const size = (model: HubModel) => shownFitBytes(details[model.repo]) ?? Number.POSITIVE_INFINITY;
  return [...models].sort((left, right) => {
    const a = size(left);
    const b = size(right);
    return a === b ? 0 : a - b;
  });
}
