import i18next from "i18next";
import type { ImageModelVariant, ImageRuntimeStatus, VideoModelVariant } from "../types";

export function number(value: number, digits = 1) {
  return value.toFixed(digits);
}

export function sizeLabel(sizeGb: number) {
  return sizeGb > 0 ? `${number(sizeGb)} GB` : i18next.t("library:size.unknown", { defaultValue: "Unknown" });
}

export function signedDelta(value: number, digits = 1, suffix = "") {
  const prefix = value > 0 ? "+" : "";
  return `${prefix}${value.toFixed(digits)}${suffix}`;
}

export function formatImageTimestamp(value: string, locale?: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  // FU-042: when a locale is passed (from ``i18n.language``), use it so
  // CJK / Cyrillic / Latin date formats render in the user's writing
  // system.  Caller omits the arg → browser default (back-compat with
  // the pre-i18n call sites that haven't been migrated yet).
  return new Intl.DateTimeFormat(locale ?? [], {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  }).format(date);
}

/**
 * A file size in the app's language: "35 GB", "4.3 MB" ("4,3 Mo" in French), "—" when it is not known. Counts in
 * thousands, as the Hub, the catalogue and the system's file windows on a Mac do.
 */
export function formatBytes(bytes: number | null | undefined, locale: string = i18next.language): string {
  if (bytes == null) return "—";
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1e3) return `${Math.round(bytes)} B`; // the formatter writes "12 byte"
  const [unit, value] = bytes >= 1e9 ? ["gigabyte", bytes / 1e9] as const
    : bytes >= 1e6 ? ["megabyte", bytes / 1e6] as const
      : ["kilobyte", bytes / 1e3] as const;
  return new Intl.NumberFormat(locale, { style: "unit", unit, maximumFractionDigits: value >= 100 ? 0 : 1 }).format(value);
}

/** Memory figures are estimates: one decimal, none from 10 GB up. */
function gbDigits(gb: number) {
  const digits = gb >= 10 ? 0 : 1;
  return { minimumFractionDigits: digits, maximumFractionDigits: digits };
}

/** An amount of memory in the app's language: "4.3 GB", "35 GB". */
export function formatGb(gb: number, locale: string = i18next.language): string {
  return new Intl.NumberFormat(locale, { style: "unit", unit: "gigabyte", ...gbDigits(gb) }).format(gb);
}

/** The same figure for a sentence that carries the unit itself ("about {need} GB"). */
export function gbFigure(gb: number, locale: string = i18next.language): string {
  return new Intl.NumberFormat(locale, gbDigits(gb)).format(gb);
}

const MONTH_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** Year and month (0 to 11, or null for a year alone) from a raw date or an English catalogue label. */
export function parseReleaseDate(primary?: string | null, secondary?: string | null): { year: number; month: number | null } | null {
  const raw = (secondary ?? "").trim();
  if (raw) {
    const shortMatch = /^(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?$/.exec(raw);
    if (shortMatch) {
      const month = shortMatch[2] ? Number(shortMatch[2]) - 1 : null;
      if (month === null || (month >= 0 && month <= 11)) return { year: Number(shortMatch[1]), month };
    }
    const parsed = new Date(raw);
    if (!Number.isNaN(parsed.getTime())) return { year: parsed.getUTCFullYear(), month: parsed.getUTCMonth() };
  }
  // The catalogue's own English labels: "Released Nov 2026", "Nov 2026", "Released 2025".
  const label = /^(?:Released\s+)?(?:([A-Z][a-z]{2})\s+)?(\d{4})$/.exec((primary ?? "").trim());
  if (label) {
    const month = label[1] ? MONTH_SHORT.indexOf(label[1]) : null;
    if (month !== -1) return { year: Number(label[2]), month };
  }
  return null;
}

/** "Nov 2026" in the app's language ("nov. 2026", "2026年11月"); a year alone when the month is unknown. */
export function releaseDateText(primary?: string | null, secondary?: string | null): string | null {
  const date = parseReleaseDate(primary, secondary);
  if (!date) return null;
  if (date.month === null) return String(date.year);
  const locale = i18next.language || "en";
  try {
    return new Intl.DateTimeFormat(locale, { month: "short", year: "numeric", timeZone: "UTC" }).format(
      new Date(Date.UTC(date.year, date.month, 1)),
    );
  } catch {
    return `${MONTH_SHORT[date.month]} ${date.year}`;
  }
}

/**
 * Return a short "Released MMM YYYY" label from a curated ``YYYY-MM`` /
 * ``YYYY-MM-DD`` release date *or* a Hugging Face ISO ``createdAt`` value, in the app's language (B0252: the
 * backend's English label used to show as is in every language). A backend label that is not a date is kept.
 */
export function formatReleaseLabel(
  primary?: string | null,
  secondary?: string | null,
): string | null {
  const date = releaseDateText(primary, secondary);
  if (date) return i18next.t("library:release.released", { date, defaultValue: "Released {date}" });
  return primary && primary.trim().length > 0 ? primary : null;
}

/**
 * A catalogue family's English ``updatedLabel`` in the app's language where it has a known shape ("Released Nov
 * 2026", "Updated Dec 2025", "Updated 3 weeks ago", "Tracked latest"); any other label is shown as it is.
 */
export function localizeUpdatedLabel(label?: string | null): string {
  const text = (label ?? "").trim();
  if (!text) return "";
  const updated = /^Updated\s+(.+)$/.exec(text);
  if (updated) {
    const date = releaseDateText(updated[1]);
    if (date) return i18next.t("library:release.updated", { date, defaultValue: "Updated {date}" });
    const ago = /^(\d+)\s+(week|month)s?\s+ago$/.exec(updated[1]);
    if (ago) {
      const value = -Number(ago[1]);
      try {
        const relative = new Intl.RelativeTimeFormat(i18next.language || "en", { numeric: "auto" }).format(value, ago[2] as "week" | "month");
        return i18next.t("library:release.updated", { date: relative, defaultValue: "Updated {date}" });
      } catch {
        return text;
      }
    }
    if (updated[1] === "this month") return i18next.t("library:release.updatedThisMonth", { defaultValue: "Updated this month" });
    return text;
  }
  if (text === "Tracked latest") return i18next.t("library:release.trackedLatest", { defaultValue: "Tracked latest" });
  return formatReleaseLabel(text) ?? text;
}

export function compactReleaseLabel(value?: string | null) {
  if (!value) return null;
  return value.replace(/^Released\s+/i, "").trim() || null;
}

export function formatImageLicenseLabel(value?: string | null) {
  if (!value) return null;
  if (value.toLowerCase() === "mit") return "MIT"; // an acronym, not the word "Mit"
  return value
    .replace(/[-_]/g, " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

/** What getting a picture or clip model downloads, every part it needs together. ``sizeGb`` is mostly the weights in
 * memory (LTX-Video: 2.0 of a 28.4 GB download) and stands in for a row the catalogue does not list. */
export function mediaDownloadGb(variant: { downloadGb?: number | null; sizeGb?: number | null }): number | null {
  return [variant.downloadGb, variant.sizeGb].find((size) => typeof size === "number" && size > 0) ?? null;
}

/** Whether the size beside a picture or clip model is what it takes on disk: once it is installed. A part of it, or
 * files it shares with another model, do not say how large its download is. */
export function showsDiskSize(variant: { availableLocally?: boolean; downloadGb?: number | null }): boolean {
  return Boolean(variant.availableLocally) || !variant.downloadGb;
}

export function imagePrimarySizeLabel(variant: ImageModelVariant) {
  // D-108: before a download, the catalogue's figure. The sum of every
  // weights file in the Hub repo (``coreWeightsGb``) counts all the versions a
  // repo holds, not the files the download pulls (60.4 GB shown for a 3.9 GB
  // sd.cpp file).
  const downloadGb = mediaDownloadGb(variant);
  if (showsDiskSize(variant) && typeof variant.onDiskGb === "number" && variant.onDiskGb > 0) {
    return i18next.t("library:size.onDisk", { defaultValue: "{size} on disk", size: sizeLabel(variant.onDiskGb) });
  }
  if (downloadGb != null) {
    return i18next.t("library:size.download", { defaultValue: "{size} download", size: sizeLabel(downloadGb) });
  }
  if (typeof variant.coreWeightsGb === "number" && variant.coreWeightsGb > 0) {
    return i18next.t("library:size.weights", { defaultValue: "{size} weights", size: sizeLabel(variant.coreWeightsGb) });
  }
  if (typeof variant.repoSizeGb === "number" && variant.repoSizeGb > 0) {
    return i18next.t("library:size.download", { defaultValue: "{size} download", size: sizeLabel(variant.repoSizeGb) });
  }
  return sizeLabel(variant.sizeGb);
}

export function imageSecondarySizeLabel(variant: ImageModelVariant) {
  if (typeof variant.sizeGb === "number" && variant.sizeGb > 0) return null; // D-108, see videoSecondarySizeLabel
  if (
    typeof variant.repoSizeGb === "number" &&
    variant.repoSizeGb > 0 &&
    typeof variant.coreWeightsGb === "number" &&
    variant.coreWeightsGb > 0 &&
    Math.abs(variant.repoSizeGb - variant.coreWeightsGb) > 0.2
  ) {
    return i18next.t("library:size.fullRepo", { defaultValue: "{size} full repo", size: sizeLabel(variant.repoSizeGb) });
  }
  return null;
}

export function videoPrimarySizeLabel(variant: VideoModelVariant) {
  // Preference order (best to worst):
  //   1. ggufFileGb — for GGUF-pinned variants, the actual quant file size.
  //      Three Q4/Q6/Q8 rows of one shared repo would otherwise all report
  //      the same onDiskGb (~12 GB total), masking per-quant footprint.
  //   2. onDiskGb — actual bytes on disk once downloaded. Ground truth for
  //      single-repo variants.
  //      Both only once it is installed (``showsDiskSize``).
  //   3. the catalogue's download size — what the download pulls, companion
  //      repos included.
  //   4. coreWeightsGb — sum of every weight file in the HF repo. Counts all
  //      the versions a repo holds (LTX-Video: 236.4 GB for a 2.0 GB
  //      download), so only for rows with no catalogue size.
  //   5. repoSizeGb — total repo size.
  const downloadGb = mediaDownloadGb(variant);
  const onDisk = showsDiskSize(variant);
  if (onDisk && typeof variant.ggufFileGb === "number" && variant.ggufFileGb > 0) {
    return i18next.t("library:size.onDisk", { defaultValue: "{size} on disk", size: sizeLabel(variant.ggufFileGb) });
  }
  if (onDisk && typeof variant.onDiskGb === "number" && variant.onDiskGb > 0) {
    return i18next.t("library:size.onDisk", { defaultValue: "{size} on disk", size: sizeLabel(variant.onDiskGb) });
  }
  if (downloadGb != null) {
    return i18next.t("library:size.download", { defaultValue: "{size} download", size: sizeLabel(downloadGb) });
  }
  if (typeof variant.coreWeightsGb === "number" && variant.coreWeightsGb > 0) {
    return i18next.t("library:size.weights", { defaultValue: "{size} weights", size: sizeLabel(variant.coreWeightsGb) });
  }
  if (typeof variant.repoSizeGb === "number" && variant.repoSizeGb > 0) {
    return i18next.t("library:size.download", { defaultValue: "{size} download", size: sizeLabel(variant.repoSizeGb) });
  }
  return sizeLabel(variant.sizeGb);
}

export function videoSecondarySizeLabel(variant: VideoModelVariant) {
  // When the full repo is meaningfully larger than just the weight files —
  // which is the case for Wan 2.2 (109 GB repo vs ~14 GB weights) — show
  // the full-repo figure so users aren't surprised by a 5-10× disk balloon
  // when HF pulls the entire tree. A catalogue row downloads by its own file
  // patterns, never the whole tree, so the repo total is not shown (D-108).
  if (typeof variant.sizeGb === "number" && variant.sizeGb > 0) return null;
  if (
    typeof variant.repoSizeGb === "number" &&
    variant.repoSizeGb > 0 &&
    typeof variant.coreWeightsGb === "number" &&
    variant.coreWeightsGb > 0 &&
    Math.abs(variant.repoSizeGb - variant.coreWeightsGb) > 0.5
  ) {
    return i18next.t("library:size.fullRepo", { defaultValue: "{size} full repo", size: sizeLabel(variant.repoSizeGb) });
  }
  return null;
}

export function imageRuntimeErrorStatus(error: unknown): ImageRuntimeStatus {
  return {
    activeEngine: "unavailable",
    realGenerationAvailable: false,
    message: error instanceof Error ? error.message : i18next.t("studio:runtimeStatus.imageUnavailable", { defaultValue: "Image runtime unavailable." }),
    missingDependencies: [],
  };
}

export function isGatedImageAccessError(message: string | null | undefined) {
  if (!message) return false;
  const lowered = message.toLowerCase();
  return (
    lowered.includes("cannot access gated repo")
    || lowered.includes("gated repo")
    || lowered.includes("authorized list")
    || lowered.includes("is gated on hugging face")
    || (lowered.includes("access to model") && lowered.includes("restricted"))
  );
}

/** What to do about a model whose terms this account has not accepted, or whose token is missing. */
export function gatedAccessText(name?: string | null): string {
  return i18next.t("studio:picturePages.gated.refused", {
    name: name ?? i18next.t("studio:picturePages.gated.thisModel", { defaultValue: "This model" }),
    defaultValue: "{name} is gated on Hugging Face. Your account or token is not approved for it yet. Open Hugging Face, request or accept access, add a read-enabled HF token in Settings, then retry.",
  });
}

export function formatImageAccessError(
  message: string | null | undefined,
  variant?: Pick<ImageModelVariant, "name" | "link"> | null,
) {
  if (!message) return "";
  if (!isGatedImageAccessError(message)) {
    return message;
  }
  return gatedAccessText(variant?.name);
}
