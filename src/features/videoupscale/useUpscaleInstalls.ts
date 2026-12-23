/**
 * The Upscale tab's two add-ons (FU-617, D0145): the fast add-on with its rows, installed on the first visit, and
 * the opt-in quality tier. Reads both statuses, follows a running install until it ends, then reads the rows again.
 * The chosen fast row lives here too, since a new list of rows can move it to the catalogue default.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import {
  cancelVideoUpscaleQualityInstall,
  getVideoUpscaleAddonStatus,
  getVideoUpscaleModels,
  getVideoUpscaleQualityStatus,
  startVideoUpscaleInstall,
  startVideoUpscaleQualityInstall,
  type VideoUpscaleAddonStatus,
  type VideoUpscaleModel,
  type VideoUpscaleQualityModel,
  type VideoUpscaleQualityStatus,
} from "../../api";
import { followStatus } from "../../utils/statusPolling";
import { defaultModelId } from "./upscaleLogic";
import { errorText } from "../../utils/errorText";

export const UPSCALE_POLL_MS = 1500;

export function useUpscaleInstalls() {
  const [addon, setAddon] = useState<VideoUpscaleAddonStatus | null>(null);
  const [addonError, setAddonError] = useState<string | null>(null);
  const [installError, setInstallError] = useState<string | null>(null);
  const [models, setModels] = useState<VideoUpscaleModel[]>([]);
  const [modelId, setModelId] = useState<string | null>(null);
  const [deinterlaceAvailable, setDeinterlaceAvailable] = useState(true);
  const [qualityModels, setQualityModels] = useState<VideoUpscaleQualityModel[]>([]);
  const [qualityStatus, setQualityStatus] = useState<VideoUpscaleQualityStatus | null>(null);
  const [qualityInstallError, setQualityInstallError] = useState<string | null>(null);
  const installPoll = useRef<(() => void) | null>(null);
  const qualityPoll = useRef<(() => void) | null>(null);

  const loadModels = useCallback(() => {
    getVideoUpscaleModels()
      .then((next) => {
        setModels(next.models);
        setQualityModels(next.qualityModels ?? []);
        setDeinterlaceAvailable(next.deinterlaceAvailable !== false);
        setModelId((current) => defaultModelId(next.models, current));
      })
      .catch(() => undefined);
  }, []);

  const stopQualityPoll = () => {
    qualityPoll.current?.();
    qualityPoll.current = null;
  };

  // The quality tier's install (D0145): followed like the fast add-on's, then the rows are read again.
  const followQualityInstall = useCallback(() => {
    stopQualityPoll();
    qualityPoll.current = followStatus({
      fetchStatus: getVideoUpscaleQualityStatus,
      onStatus: (next) => {
        setQualityStatus(next);
        if (!next.job.running) loadModels();
      },
      isDone: (next) => !next.job.running,
      onGiveUp: (err) => {
        setQualityStatus((current) => (current ? { ...current, job: { ...current.job, running: false } } : current));
        setQualityInstallError(errorText(err));
      },
      intervalMs: UPSCALE_POLL_MS,
    });
  }, [loadModels]);

  useEffect(() => {
    let cancelled = false;
    getVideoUpscaleQualityStatus()
      .then((next) => {
        if (cancelled) return;
        setQualityStatus(next);
        if (next.job.running) followQualityInstall();
      })
      .catch(() => undefined); // an older backend: the quality tier stays hidden
    return () => {
      cancelled = true;
      stopQualityPoll();
    };
  }, [followQualityInstall]);

  const installQuality = () => {
    setQualityInstallError(null);
    startVideoUpscaleQualityInstall()
      .then((next) => {
        setQualityStatus(next);
        followQualityInstall();
      })
      .catch((err: unknown) => setQualityInstallError(errorText(err)));
  };

  const cancelQualityInstall = () => {
    cancelVideoUpscaleQualityInstall().then(setQualityStatus).catch((err: unknown) => setQualityInstallError(errorText(err)));
  };

  const stopInstallPoll = () => {
    installPoll.current?.();
    installPoll.current = null;
  };

  const followInstall = useCallback(() => {
    stopInstallPoll();
    installPoll.current = followStatus({
      fetchStatus: getVideoUpscaleAddonStatus,
      onStatus: (next) => {
        setAddon(next);
        if (!next.job.running) loadModels();
      },
      isDone: (next) => !next.job.running,
      onGiveUp: (err) => {
        setAddon((current) => (current ? { ...current, job: { ...current.job, running: false } } : current));
        setInstallError(errorText(err));
      },
      intervalMs: UPSCALE_POLL_MS,
    });
  }, [loadModels]);

  useEffect(() => {
    let cancelled = false;
    getVideoUpscaleAddonStatus()
      .then((next) => {
        if (cancelled) return;
        setAddon(next);
        if (next.job.running) followInstall();
      })
      .catch((err: unknown) => {
        if (!cancelled) setAddonError(errorText(err));
      });
    loadModels();
    return () => {
      cancelled = true;
      stopInstallPoll();
    };
  }, [followInstall, loadModels]);

  const install = (ids?: string[]) => {
    setInstallError(null);
    startVideoUpscaleInstall(ids)
      .then((next) => {
        setAddon(next);
        followInstall();
      })
      .catch((err: unknown) => setInstallError(errorText(err)));
  };

  const refreshAddon = useCallback(() => getVideoUpscaleAddonStatus().then(setAddon), []);

  return {
    addon,
    refreshAddon,
    addonError,
    installError,
    install,
    models,
    modelId,
    setModelId,
    deinterlaceAvailable,
    qualityModels,
    qualityStatus,
    qualityInstallError,
    installQuality,
    cancelQualityInstall,
  };
}
