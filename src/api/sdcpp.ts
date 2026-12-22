/** stable-diffusion.cpp's Install button (D0297): what runs now, what this computer can install, and the job. */

import { deleteJson, fetchJson, postJson } from "./index";

export interface SdcppJob {
  phase: "idle" | "downloading" | "unpacking" | "checking" | "done" | "error" | "cancelled";
  running: boolean;
  cancelling: boolean;
  bytesDone: number;
  bytesTotal: number;
  /** network | checksum | disk | archive | visualCpp | library | noGpu | start | unsupported | other */
  errorCode: string | null;
  /** The same in full, in English. */
  error: string | null;
  startedAt: number;
  finishedAt: number;
}

export interface SdcppStatus {
  /** What runs: a copy named or bundled with the app, a person's own build, the installed one, or nothing. */
  source: "bundled" | "own" | "installed" | null;
  path: string | null;
  installed: boolean;
  removable: boolean;
  /** Whole builds are on the disk, but none is used: the record of which one to use is gone or damaged, or that one does
   * not start. Remove deletes them too. */
  unusedBuild: boolean;
  installedBuild: number | null;
  pinnedBuild: number;
  updateAvailable: boolean;
  /** The own build's number when a model in the catalogue needs a newer one. */
  ownBuildOutdated: number | null;
  /** The own build's path when it cannot run on this computer, so it is not the one in use. */
  brokenOwnBuild: string | null;
  canInstall: boolean;
  reasonCode: string | null;
  reason: string | null;
  kind: "metal" | "cuda" | "vulkan" | null;
  downloadBytes: number | null;
  /** The free disk space an install asks for. */
  diskBytes: number | null;
  buildScript: string;
  job: SdcppJob;
}

export async function getSdcppStatus(): Promise<SdcppStatus> {
  return await fetchJson<SdcppStatus>("/api/setup/sdcpp");
}

export async function startSdcppInstall(): Promise<SdcppStatus> {
  return await postJson<SdcppStatus>("/api/setup/sdcpp/install", {}, 30000);
}

export async function cancelSdcppInstall(): Promise<SdcppStatus> {
  return await postJson<SdcppStatus>("/api/setup/sdcpp/cancel", {}, 30000);
}

export async function removeSdcpp(): Promise<SdcppStatus> {
  return await deleteJson<SdcppStatus>("/api/setup/sdcpp", undefined, 60000);
}
