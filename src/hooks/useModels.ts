import i18next from "i18next";
import { useEffect, useRef, useState } from "react";
import {
  downloadModel,
  cancelDownload,
  deleteModelDownload,
  getDownloadStatus,
} from "../api";
import type { DownloadStatus } from "../api";
import {
  defaultVariantForFamily,
  buildDownloadStatusMap,
  modelFamilyMatchesDiscoverQuery,
  pendingDownloadStatus,
  failedDownloadStatus,
} from "../utils";
import { CHAT_MODELS_DEFAULT_SORT, type ChatModelsSort } from "../components/models/adapters/chat";
import type {
  ModelFamily,
} from "../types";
import { useHubSearch } from "./useHubSearch";

export function useModels(
  backendOnline: boolean,
  activeChatId: string,
  curatedFamilies: ModelFamily[],
  setError: (msg: string | null) => void,
  refreshWorkspace: (preferredChatId?: string) => Promise<unknown>,
) {
  const [searchInput, setSearchInput] = useState("");
  const [searchResults, setSearchResults] = useState<ModelFamily[]>(curatedFamilies);
  const [detailFamilyId, setDetailFamilyId] = useState<string | null>(null);
  const [selectedFamilyId, setSelectedFamilyId] = useState("");
  const [selectedVariantId, setSelectedVariantId] = useState("");
  const [activeDownloads, setActiveDownloads] = useState<Record<string, DownloadStatus>>({});
  const [discoverCapFilter, setDiscoverCapFilter] = useState<string | null>(null);
  const [discoverFormatFilter, setDiscoverFormatFilter] = useState<string | null>(null);
  const [discoverAccelFilter, setDiscoverAccelFilter] = useState<string | null>(null);
  // Chat Models page (FU-129): backend filter and sort live here, next to
  // the search and the other filters, so they survive tab switches.
  const [chatModelsBackendFilter, setChatModelsBackendFilter] = useState<string | null>(null);
  const [chatModelsSort, setChatModelsSort] = useState<ChatModelsSort>(CHAT_MODELS_DEFAULT_SORT);
  const [chatModelsSortDir, setChatModelsSortDir] = useState<"asc" | "desc">("desc");

  // The Hugging Face half of the Chat Models search; here so it survives tab switches.
  const hub = useHubSearch(searchInput, backendOnline);

  // Keep curated families in sync when workspace refreshes (without
  // retriggering the search effect, which would cancel in-flight API calls).
  const curatedRef = useRef(curatedFamilies);
  curatedRef.current = curatedFamilies;

  useEffect(() => {
    const localSearch = searchInput.trim();
    if (!localSearch) {
      setSearchResults(curatedRef.current);
      return;
    }
    setSearchResults(curatedRef.current.filter((family) => modelFamilyMatchesDiscoverQuery(family, localSearch)));
  }, [curatedFamilies, searchInput]); // eslint-disable-line react-hooks/exhaustive-deps

  // Recover active downloads after navigation or app reload so every view can
  // render the same in-flight state, not just the Discover tab that started it.
  useEffect(() => {
    if (!backendOnline) {
      setActiveDownloads({});
      return;
    }
    let cancelled = false;
    void (async () => {
      try {
        const statuses = await getDownloadStatus();
        if (!cancelled) {
          setActiveDownloads(buildDownloadStatusMap(statuses));
        }
      } catch {
        // Keep whatever state we already have; the polling effect will retry
        // once there is an active download or the user starts a new one.
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [backendOnline]);

  // Search result selection sync
  useEffect(() => {
    if (!searchResults.length) {
      setSelectedFamilyId("");
      setSelectedVariantId("");
      return;
    }
    const familyValid = searchResults.some((family) => family.id === selectedFamilyId);
    const nextFamilyId = familyValid ? selectedFamilyId : searchResults[0].id;
    if (nextFamilyId !== selectedFamilyId) {
      setSelectedFamilyId(nextFamilyId);
    }
    const family = searchResults.find((f) => f.id === nextFamilyId) ?? searchResults[0];
    if (family && !family.variants.some((v) => v.id === selectedVariantId)) {
      const dv = defaultVariantForFamily(family);
      if (dv) setSelectedVariantId(dv.id);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchResults]);

  // Download status polling
  const hasActiveDownloads = Object.values(activeDownloads).some((d) => d.state === "downloading");
  useEffect(() => {
    if (!hasActiveDownloads || !backendOnline) return;
    const interval = window.setInterval(() => {
      void (async () => {
        try {
          const statuses = await getDownloadStatus();
          setActiveDownloads(buildDownloadStatusMap(statuses));
          if (statuses.some((s) => s.state === "completed")) {
            void refreshWorkspace(activeChatId || undefined);
          }
        } catch { /* ignore */ }
      })();
    }, 2000);
    return () => window.clearInterval(interval);
  }, [hasActiveDownloads, backendOnline, activeChatId, refreshWorkspace]);

  /** ``file`` picks one quant of a GGUF repo; without it the saved pick or the usual files are fetched. */
  async function handleDownloadModel(repo: string, file?: string) {
    setError(null);
    try {
      setActiveDownloads((prev) => ({ ...prev, [repo]: pendingDownloadStatus(repo, prev[repo]) }));
      const download = await downloadModel(repo, file);
      setActiveDownloads((prev) => ({ ...prev, [repo]: download }));
    } catch (err) {
      setError(err instanceof Error ? err.message : i18next.t("common:actionErrors.download", { defaultValue: "Download failed" }));
      setActiveDownloads((prev) => ({ ...prev, [repo]: failedDownloadStatus(repo, String(err)) }));
    }
  }

  async function handleCancelModelDownload(repo: string) {
    setError(null);
    try {
      const download = await cancelDownload(repo);
      setActiveDownloads((prev) => ({ ...prev, [repo]: download }));
    } catch (err) {
      setError(err instanceof Error ? err.message : i18next.t("common:actionErrors.downloadPause", { defaultValue: "Could not pause download" }));
    }
  }

  /** ``path`` names the copy that goes; without it the backend takes the folder the download writes to. */
  async function handleDeleteModelDownload(repo: string, path?: string) {
    setError(null);
    try {
      await deleteModelDownload(repo, path);
      const statuses = await getDownloadStatus();
      setActiveDownloads(buildDownloadStatusMap(statuses));
      await refreshWorkspace(activeChatId || undefined);
    } catch (err) {
      setError(err instanceof Error ? err.message : i18next.t("common:actionErrors.downloadDelete", { defaultValue: "Could not delete download" }));
    }
  }

  return {
    searchInput,
    setSearchInput,
    searchResults,
    hub,
    detailFamilyId,
    setDetailFamilyId,
    selectedFamilyId,
    selectedVariantId,
    activeDownloads,
    discoverCapFilter,
    setDiscoverCapFilter,
    discoverFormatFilter,
    setDiscoverFormatFilter,
    discoverAccelFilter,
    setDiscoverAccelFilter,
    chatModelsBackendFilter,
    setChatModelsBackendFilter,
    chatModelsSort,
    setChatModelsSort,
    chatModelsSortDir,
    setChatModelsSortDir,
    handleDownloadModel,
    handleCancelModelDownload,
    handleDeleteModelDownload,
  };
}
