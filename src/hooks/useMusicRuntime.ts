/**
 * Music catalog, runtime, the music pack install and weight downloads: what the Music Models page and the
 * Studio header read. Polls downloads while one is running and the install job while it is running, then
 * re-reads the catalog and runtime so "Installed" appears without a reload.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  cancelAceMusicInstall,
  cancelMusicDownload,
  cancelMusicInstall,
  cancelSoundInstall,
  deleteMusicDownload,
  downloadMusicModel,
  getAceMusicInstallStatus,
  getMusicCatalog,
  getMusicDownloadStatus,
  getMusicInstallStatus,
  getMusicRuntime,
  getSoundInstallStatus,
  saveMusicEmbedTag,
  saveMusicSettings,
  startAceMusicInstall,
  startMusicInstall,
  startSoundInstall,
} from "../api";
import type { DownloadStatus } from "../api";
import { useKeptState } from "./useKeptState";
import type { MusicInstallJob, MusicModelFamily, MusicRuntimeStatus } from "../types";
import { MAX_POLL_FAILURES, flattenVariants, pickDefaultVariant, pollDelay } from "../features/music/musicLogic";
import type { MusicMode } from "../features/music/musicLogic";
import { errorText } from "../utils/errorText";
import { useOwnError } from "./useOwnError";

const INSTALL_POLL_MS = 1500;

export function useMusicRuntime(
  backendOnline: boolean,
  setErrorProp: (message: string | null, only?: string) => void,
  mode: MusicMode = "song",
) {
  const errorRef = useRef(setErrorProp);
  errorRef.current = setErrorProp;
  const setError = useCallback((text: string | null) => errorRef.current(text), []);
  const tellRuntimeError = useOwnError(setErrorProp);
  const tellCatalogError = useOwnError(setErrorProp);
  const [families, setFamilies] = useState<MusicModelFamily[]>([]);
  const [runtime, setRuntime] = useState<MusicRuntimeStatus | null>(null);
  const [downloads, setDownloads] = useState<Record<string, DownloadStatus>>({});
  const [installJob, setInstallJob] = useState<MusicInstallJob | null>(null);
  const [soundInstallJob, setSoundInstallJob] = useState<MusicInstallJob | null>(null);
  const [aceMusicInstallJob, setAceMusicInstallJob] = useState<MusicInstallJob | null>(null);
  const [catalogLoaded, setCatalogLoaded] = useState(false);
  const [selectedModelId, setSelectedModelId] = useKeptState<string | null>("chaosengine.musicModel.v1", null);
  const [selectedSoundModelId, setSelectedSoundModelId] = useKeptState<string | null>("chaosengine.soundModel.v1", null);
  const downloadingRef = useRef(false);
  /** Set when the download status stopped answering and polling gave up. */
  const [downloadPollError, setDownloadPollError] = useState<string | null>(null);

  const refreshRuntime = useCallback(async () => {
    try {
      const next = await getMusicRuntime();
      setRuntime(next);
      setInstallJob((previous) => (previous?.running ? previous : next.install));
      if (next.sound) setSoundInstallJob((previous) => (previous?.running ? previous : next.sound?.install ?? null));
      if (next.acemusic) setAceMusicInstallJob((previous) => (previous?.running ? previous : next.acemusic?.install ?? null));
      tellRuntimeError(null);
    } catch (err) {
      tellRuntimeError(errorText(err));
    }
  }, [tellRuntimeError]);

  const refreshCatalog = useCallback(async () => {
    try {
      const next = await getMusicCatalog();
      setFamilies(next.families);
      setCatalogLoaded(true);
      tellCatalogError(null);
    } catch (err) {
      tellCatalogError(errorText(err));
    }
  }, [tellCatalogError]);

  const refreshDownloads = useCallback(async () => {
    try {
      const rows = await getMusicDownloadStatus();
      setDownloads(Object.fromEntries(rows.map((row) => [row.repo, row])));
      return rows;
    } catch {
      return [];
    }
  }, []);

  /** One poll that reports whether the status endpoint answered. */
  const pollDownloads = useCallback(async (): Promise<string | null> => {
    try {
      const rows = await getMusicDownloadStatus();
      setDownloads(Object.fromEntries(rows.map((row) => [row.repo, row])));
      return null;
    } catch (err) {
      return errorText(err);
    }
  }, []);

  const refreshMusicData = useCallback(async () => {
    setDownloadPollError(null);
    await Promise.all([refreshCatalog(), refreshRuntime(), refreshDownloads()]);
  }, [refreshCatalog, refreshRuntime, refreshDownloads]);

  useEffect(() => {
    if (backendOnline) void refreshMusicData();
  }, [backendOnline, refreshMusicData]);

  // Poll downloads while one runs; the catalog is re-read when the last one finishes.
  const anyDownloading = Object.values(downloads).some((row) => row.state === "downloading");
  useEffect(() => {
    if (!anyDownloading) {
      if (downloadingRef.current) {
        downloadingRef.current = false;
        void refreshCatalog();
        void refreshRuntime();
      }
      return;
    }
    downloadingRef.current = true;
    if (downloadPollError) return; // gave up; a manual refresh clears this and polling resumes
    // Each failed poll waits longer (2, 4, 8 ... 30 s); after a run of failures it stops and says so.
    let failures = 0;
    let timer: number | undefined;
    let stopped = false;
    const tick = async () => {
      const failure = await pollDownloads();
      if (stopped) return;
      failures = failure === null ? 0 : failures + 1;
      if (failure === null) setDownloadPollError(null);
      if (failures >= MAX_POLL_FAILURES) {
        setDownloadPollError(failure);
        return;
      }
      timer = window.setTimeout(() => void tick(), pollDelay(failures));
    };
    timer = window.setTimeout(() => void tick(), pollDelay(0));
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [anyDownloading, downloadPollError, pollDownloads, refreshCatalog, refreshRuntime]);

  // Poll the install job while it runs; a finished job re-reads the runtime and catalog.
  const installRunning = Boolean(installJob?.running);
  useEffect(() => {
    if (!installRunning) return;
    const timer = window.setInterval(() => {
      void getMusicInstallStatus()
        .then((job) => {
          setInstallJob(job);
          if (!job.running) void refreshMusicData();
        })
        .catch(() => undefined);
    }, INSTALL_POLL_MS);
    return () => window.clearInterval(timer);
  }, [installRunning, refreshMusicData]);

  // Sound rows (Stable Audio Open) have their own mode, pack and model picker: the music lists leave them out.
  const musicFamilies = useMemo(() => families.filter((family) => family.kind !== "sound"), [families]);
  const soundVariants = useMemo(() => flattenVariants(families.filter((family) => family.kind === "sound")), [families]);
  const installedSoundVariants = useMemo(() => soundVariants.filter((variant) => variant.availableLocally), [soundVariants]);
  // The chosen sound model, else the first one that is downloaded (so a person who only has the full model gets
  // it), else the catalog's first (the small default).
  const soundVariant = useMemo(
    () => soundVariants.find((variant) => variant.id === selectedSoundModelId) ?? installedSoundVariants[0] ?? soundVariants[0] ?? null,
    [soundVariants, installedSoundVariants, selectedSoundModelId],
  );
  const variants = useMemo(() => flattenVariants(musicFamilies), [musicFamilies]);
  // The Studio's mode picks the default until a model is chosen: a song starts on ACE Music when it is ready.
  const defaultVariant = useMemo(() => pickDefaultVariant(musicFamilies, mode), [musicFamilies, mode]);
  const selectedVariant = useMemo(
    () => variants.find((variant) => variant.id === selectedModelId) ?? defaultVariant,
    [variants, selectedModelId, defaultVariant],
  );
  const installedVariants = useMemo(
    () => variants.filter((variant) => variant.availableLocally && (variant.missingRequires ?? []).length === 0),
    [variants],
  );

  // Poll the sounds pack install while it runs, like the music pack's.
  const soundInstallRunning = Boolean(soundInstallJob?.running);
  useEffect(() => {
    if (!soundInstallRunning) return;
    const timer = window.setInterval(() => {
      void getSoundInstallStatus()
        .then((job) => {
          setSoundInstallJob(job);
          if (!job.running) void refreshMusicData();
        })
        .catch(() => undefined);
    }, INSTALL_POLL_MS);
    return () => window.clearInterval(timer);
  }, [soundInstallRunning, refreshMusicData]);

  // And ACE Music's.
  const aceMusicInstallRunning = Boolean(aceMusicInstallJob?.running);
  useEffect(() => {
    if (!aceMusicInstallRunning) return;
    const timer = window.setInterval(() => {
      void getAceMusicInstallStatus()
        .then((job) => {
          setAceMusicInstallJob(job);
          if (!job.running) void refreshMusicData();
        })
        .catch(() => undefined);
    }, INSTALL_POLL_MS);
    return () => window.clearInterval(timer);
  }, [aceMusicInstallRunning, refreshMusicData]);

  const startAceMusicPackInstall = useCallback(async () => {
    setError(null);
    try {
      setAceMusicInstallJob(await startAceMusicInstall());
    } catch (err) {
      setError(errorText(err));
    }
  }, [setError]);

  const cancelAceMusicPackInstall = useCallback(async () => {
    setError(null);
    try {
      setAceMusicInstallJob(await cancelAceMusicInstall());
    } catch (err) {
      setError(errorText(err));
    }
  }, [setError]);

  const startSoundPackInstall = useCallback(async () => {
    setError(null);
    try {
      setSoundInstallJob(await startSoundInstall());
    } catch (err) {
      setError(errorText(err));
    }
  }, [setError]);

  const cancelSoundPackInstall = useCallback(async () => {
    setError(null);
    try {
      setSoundInstallJob(await cancelSoundInstall());
    } catch (err) {
      setError(errorText(err));
    }
  }, [setError]);

  const startInstall = useCallback(async () => {
    setError(null);
    try {
      setInstallJob(await startMusicInstall());
    } catch (err) {
      setError(errorText(err));
    }
  }, [setError]);

  const cancelInstall = useCallback(async () => {
    setError(null);
    try {
      setInstallJob(await cancelMusicInstall());
    } catch (err) {
      setError(errorText(err));
    }
  }, [setError]);

  /** D-34: the AI tag in new files. Lives in the app settings; the runtime reports it back. */
  const setEmbedTag = useCallback(
    async (on: boolean) => {
      setError(null);
      try {
        await saveMusicEmbedTag(on);
        await refreshRuntime();
      } catch (err) {
        setError(errorText(err));
      }
    },
    [setError, refreshRuntime],
  );

  /** The folder finished tracks are also copied into ("" = the Library only); the backend checks it. */
  const setOutputDirectory = useCallback(
    async (path: string) => {
      setError(null);
      try {
        await saveMusicSettings({ outputDirectory: path });
        await refreshRuntime();
      } catch (err) {
        setError(errorText(err));
      }
    },
    [setError, refreshRuntime],
  );

  const setIdleMinutes = useCallback(
    async (minutes: number) => {
      setError(null);
      try {
        await saveMusicSettings({ idleUnloadMinutes: minutes });
        await refreshRuntime();
      } catch (err) {
        setError(errorText(err));
      }
    },
    [setError, refreshRuntime],
  );

  const startDownload = useCallback(
    async (repo: string) => {
      setError(null);
      try {
        const row = await downloadMusicModel(repo);
        setDownloads((previous) => ({ ...previous, [row.repo]: row }));
      } catch (err) {
        setError(errorText(err));
      }
    },
    [setError],
  );

  const pauseDownload = useCallback(
    async (repo: string) => {
      setError(null);
      try {
        const row = await cancelMusicDownload(repo);
        setDownloads((previous) => ({ ...previous, [row.repo]: row }));
      } catch (err) {
        setError(errorText(err));
      }
    },
    [setError],
  );

  const deleteDownload = useCallback(
    async (repo: string, downloadOnly = false) => {
      setError(null);
      try {
        await deleteMusicDownload(repo, downloadOnly);
        setDownloads((previous) => {
          const next = { ...previous };
          delete next[repo];
          return next;
        });
        await Promise.all([refreshCatalog(), refreshRuntime()]);
      } catch (err) {
        setError(errorText(err));
      }
    },
    [setError, refreshCatalog, refreshRuntime],
  );

  return {
    families,
    variants,
    runtime,
    downloads,
    downloadPollError,
    installJob,
    soundInstallJob,
    soundVariants,
    installedSoundVariants,
    soundVariant,
    setSelectedSoundModelId,
    startSoundPackInstall,
    cancelSoundPackInstall,
    aceMusicInstallJob,
    startAceMusicPackInstall,
    cancelAceMusicPackInstall,
    catalogLoaded,
    selectedModelId,
    setSelectedModelId,
    selectedVariant,
    installedVariants,
    hasInstalledModel: installedVariants.length > 0,
    refreshMusicData,
    refreshRuntime,
    startInstall,
    cancelInstall,
    setEmbedTag,
    setIdleMinutes,
    setOutputDirectory,
    startDownload,
    pauseDownload,
    deleteDownload,
  };
}
