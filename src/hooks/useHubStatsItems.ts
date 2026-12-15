import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { getHfStats, type HfRepoStats } from "../api/models";

type DetailItem = { label: string; value: string };

let cache: Record<string, HfRepoStats> | null = null;
let inflight: Promise<Record<string, HfRepoStats>> | null = null;

/** One shared read of the cached Hugging Face numbers; an empty answer is not kept, so a later row asks again. */
function loadStats(): Promise<Record<string, HfRepoStats>> {
  if (cache) return Promise.resolve(cache);
  inflight ??= getHfStats()
    .then((response) => {
      if (Object.keys(response.repos).length > 0) cache = response.repos;
      return response.repos;
    })
    .catch(() => ({} as Record<string, HfRepoStats>))
    .finally(() => {
      inflight = null;
    });
  return inflight;
}

/** Test hook: forget the shared read. */
export function resetHubStatsCache(): void {
  cache = null;
  inflight = null;
}

export { loadStats as loadHubStats };

type Translate = (key: string, options: { defaultValue: string }) => string;

/** The rows for one repo's numbers: release date, likes, and downloads (all time, else the last 30 days). */
export function hubStatsItems(entry: HfRepoStats | undefined, t: Translate, locale: string): DetailItem[] {
  if (!entry) return [];
  const count = (value: number) => new Intl.NumberFormat(locale, { notation: "compact", maximumFractionDigits: 1 }).format(value);
  const items: DetailItem[] = [];
  const created = entry.createdAt ? new Date(entry.createdAt) : null;
  if (created && !Number.isNaN(created.getTime())) {
    items.push({
      label: t("hubStats.created", { defaultValue: "On Hugging Face since" }),
      value: new Intl.DateTimeFormat(locale, { dateStyle: "medium" }).format(created),
    });
  }
  if (typeof entry.likes === "number" && entry.likes >= 0) {
    items.push({ label: t("hubStats.likes", { defaultValue: "Likes" }), value: count(entry.likes) });
  }
  if (typeof entry.downloadsAllTime === "number" && entry.downloadsAllTime > 0) {
    items.push({ label: t("hubStats.downloadsAllTime", { defaultValue: "Downloads, all time" }), value: count(entry.downloadsAllTime) });
  } else if (typeof entry.downloads === "number" && entry.downloads > 0) {
    items.push({ label: t("hubStats.downloads30", { defaultValue: "Downloads, last 30 days" }), value: count(entry.downloads) });
  }
  return items;
}

const RETRY_MS = 15000;
const MAX_RETRIES = 3;

/**
 * Detail rows (release date, likes, downloads) for a repo, or none while the backend has no numbers for it
 * (offline, first run, a repo the Hub does not list). The backend fills its cache in the background, so an empty
 * first answer is asked again a few times.
 */
export function useHubStatsItems(): (repo: string | null | undefined) => DetailItem[] {
  const { t, i18n } = useTranslation("library");
  const [stats, setStats] = useState<Record<string, HfRepoStats>>(cache ?? {});

  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const attempt = (left: number) => {
      void loadStats().then((repos) => {
        if (!alive) return;
        if (Object.keys(repos).length > 0) setStats(repos);
        else if (left > 0) timer = setTimeout(() => attempt(left - 1), RETRY_MS);
      });
    };
    attempt(MAX_RETRIES);
    return () => {
      alive = false;
      if (timer) clearTimeout(timer);
    };
  }, []);

  return (repo) => hubStatsItems(repo ? stats[repo] : undefined, t, i18n.language);
}
