import i18next from "i18next";
import { isRequestTimeout } from "../api/requestErrors";
import { mediaDownloadGb } from "./format";
import { openingModel } from "./openingModel";
import type { VideoModelFamily, VideoModelVariant, VideoRuntimeStatus } from "../types";

export * from "./videoMemory";

export function flattenVideoVariants(families: VideoModelFamily[]): VideoModelVariant[] {
  return families.flatMap((family) => family.variants);
}

export function defaultVideoVariantForFamily(family?: VideoModelFamily | null): VideoModelVariant | null {
  if (!family) return null;
  return family.variants.find((variant) => variant.id === family.defaultVariantId) ?? family.variants[0] ?? null;
}

/** Whether clips can be made with this row now: it is installed and what it runs on is here. The one place that says so. */
export function videoVariantUsable(variant: VideoModelVariant | null | undefined): boolean {
  return variant?.availableLocally === true && !variant.engineMissing;
}

/** The row Video Studio opens on (see ``openingModel``), else the first family's default. */
export function defaultVideoVariantFor(families: VideoModelFamily[]): VideoModelVariant | null {
  return openingModel(flattenVideoVariants(families), ["clip-from-words", "clip-from-picture"], videoVariantUsable)
    ?? defaultVideoVariantForFamily(families[0]);
}

export function findVideoVariantById(families: VideoModelFamily[], variantId: string): VideoModelVariant | null {
  for (const family of families) {
    const match = family.variants.find((variant) => variant.id === variantId);
    if (match) return match;
  }
  return null;
}

/** The steps that run: a model whose engine sets the count itself (`fixedSteps`) keeps its own. */
export function videoRunSteps(variant: VideoModelVariant | null | undefined, steps: number): number {
  return variant?.fixedSteps ? variant.defaultSteps ?? steps : steps;
}

export function findVideoVariantByRepo(
  families: VideoModelFamily[],
  repo: string | null | undefined,
): VideoModelVariant | null {
  if (!repo) return null;
  for (const family of families) {
    const match = family.variants.find((variant) => variant.repo === repo);
    if (match) return match;
  }
  return null;
}

export function videoDownloadRepos(variant: VideoModelVariant): string[] {
  const repos = [variant.repo];
  if (variant.ggufRepo && variant.ggufFile) repos.push(variant.ggufRepo);
  if (variant.hasLocalData && variant.textEncoderRepo) repos.push(variant.textEncoderRepo);
  return repos;
}

export function videoDownloadStatusForVariant<T extends { state: string }>(
  downloads: Record<string, T>,
  variant: VideoModelVariant,
): T | undefined {
  const exactVariantStatus = downloads[variant.id];
  if (exactVariantStatus) return exactVariantStatus;
  return undefined;
}

export function videoDeleteRepoForVariant<T extends { repo?: string | null }>(
  variant: VideoModelVariant,
  downloadState?: T,
): string {
  const activeRepo = String(downloadState?.repo ?? "").trim();
  if (activeRepo) return activeRepo;
  const primaryLocalRepo = String(variant.primaryLocalRepo ?? "").trim();
  if (primaryLocalRepo) return primaryLocalRepo;
  const [firstLocalRepo] = variant.localDataRepos ?? [];
  if (firstLocalRepo) return firstLocalRepo;
  return variant.repo;
}

/** What a delete of ``repo`` removes for ``variant``: its own repo, or a
 * download it shares with other rows (pinned GGUF, text encoder, another
 * component). */
export type VideoDeleteRepoKind = "primary" | "gguf" | "textEncoder" | "component";

export function videoDeleteRepoKind(variant: VideoModelVariant, repo: string): VideoDeleteRepoKind {
  if (repo === variant.ggufRepo) return "gguf";
  if (repo === variant.textEncoderRepo) return "textEncoder";
  if (repo !== variant.repo) return "component";
  return "primary";
}

export function videoDiscoverVariantHaystack(variant: VideoModelVariant): string {
  return [
    variant.name,
    variant.familyName ?? "",
    variant.provider,
    variant.repo,
    variant.runtime,
    variant.recommendedResolution,
    variant.note,
    String(mediaDownloadGb(variant)),
    String(variant.defaultDurationSeconds),
    variant.taskSupport.join(" "),
    variant.styleTags.join(" "),
  ]
    .join(" ")
    .toLowerCase();
}

export function videoDiscoverFamilyHaystack(family: VideoModelFamily): string {
  return [
    family.name,
    family.provider,
    family.headline,
    family.summary,
    family.updatedLabel,
    family.badges.join(" "),
  ]
    .join(" ")
    .toLowerCase();
}

export function videoDiscoverVariantMatchesQuery(variant: VideoModelVariant, query: string): boolean {
  if (!query) return true;
  return videoDiscoverVariantHaystack(variant).includes(query);
}

export function videoDiscoverFamilyMatchesQuery(family: VideoModelFamily, query: string): boolean {
  if (!query) return true;
  return videoDiscoverFamilyHaystack(family).includes(query);
}

/** WebKit's ``fetch()`` (Safari + macOS Tauri's WKWebView) produces the
 * literal string ``"Load failed"`` when it can't reach the server — for
 * example after the Python sidecar dies from an MPS OOM. Chromium produces
 * ``"Failed to fetch"``. Both bubble up unchanged through ``fetchJson`` and
 * land in the runtime status message verbatim, where they read to the user
 * as a Diffusers / video runtime problem rather than a backend transport
 * problem. We translate them here so the Studio shows actionable copy
 * (mentioning Restart Backend) instead of two cryptic words. */
function isFetchTransportError(message: string): boolean {
  const trimmed = message.trim().toLowerCase();
  return (
    trimmed === "load failed"
    || trimmed === "failed to fetch"
    || trimmed === "networkerror when attempting to fetch resource."
    || trimmed.startsWith("networkerror")
  );
}

/** Timeout strings from ``fetchJson`` — the video runtime probe has a 30s
 * cap and will re-throw as ``"Request to /api/video/runtime timed out
 * after 30s"`` when the backend is too slow to answer (e.g. first-boot
 * torch import on Windows with a cold disk). */
function isFetchTimeoutError(error: unknown, message: string): boolean {
  return isRequestTimeout(error) || /\btimed out after\b/i.test(message);
}

export function videoRuntimeErrorStatus(error: unknown): VideoRuntimeStatus {
  const rawMessage = error instanceof Error ? error.message : "";
  let message: string;
  if (isFetchTransportError(rawMessage)) {
    // Don't say "Backend is not responding" — the global BACKEND ONLINE
    // pill is driven from the ``/api/health`` probe and may well still be
    // green while the video runtime probe fails (common during a backend
    // restart, or the first probe of a sidecar's life when torch is
    // importing). Name the specific subsystem so the UI isn't internally
    // contradictory.
    message = i18next.t("studio:runtimeStatus.videoNoAnswer", { defaultValue: "Video runtime did not respond — the backend is likely still loading PyTorch. First boot can take 30–60 seconds on Windows or Linux. This page will retry automatically; use Restart backend if it persists for more than a minute." });
  } else if (isFetchTimeoutError(error, rawMessage)) {
    message = i18next.t("studio:runtimeStatus.videoTimedOut", { defaultValue: "Video runtime probe timed out after 30 seconds — PyTorch is still importing in the backend. On Windows/Linux with a cold disk this can take up to ~60 seconds on first boot. This page will retry automatically; use Restart backend if it persists for more than a minute." });
  } else {
    message = rawMessage || i18next.t("studio:runtimeStatus.videoUnavailable", { defaultValue: "Video runtime unavailable." });
  }
  return {
    activeEngine: "unavailable",
    realGenerationAvailable: false,
    message,
    missingDependencies: [],
  };
}
