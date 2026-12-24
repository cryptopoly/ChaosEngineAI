import type { Say } from "../utils/saidText";

/** What pictures a model takes on the engine that runs it here (backend `media_input.picture_input`). */
export interface PictureInput {
  /** `look`: keeps a character's look from pictures. `redraw`: draws over one start picture. `start`: a clip's
   * first frame. `none`: words only. */
  use: "none" | "look" | "redraw" | "start";
  /** How many pictures one run takes. */
  count: number;
  /** A clip can also end on a picture. */
  endFrame: boolean;
  /** A clip can follow a voice clip (lip sync). */
  soundGuide: boolean;
}

/** What a row lacks to run: the program its model runs on (backend `helpers/engine_presence.py`). */
export interface EngineMissing {
  /** `sdcpp`, `mflux`, `ltx2-mlx`, `mlx-video` or `nunchaku`. */
  engine: string;
  name: string;
  /** The app can install it; the model then stays recommended and its download brings the engine. */
  installable: boolean;
  /** Why this computer has no build of it (a key of `sdcppReasonText`), when that is why the app cannot install it. */
  reasonCode?: string | null;
  /** What the installer downloads, GB, when known. */
  downloadGb: number | null;
  /** The free disk space the installer asks for, GB, when known. */
  diskGb?: number | null;
  /** Set when the engine is there but too old for this model: the build in use, and the first one that runs it. */
  build?: number | null;
  minBuild?: number | null;
  /** The backend's sentence, as an API caller gets it. */
  message: string;
}

/** What a model takes and what a model can use on this computer, of one that is probably too large here. */
export interface TooLarge {
  needGb: number | null;
  usableGb: number | null;
  /** It needs more than all the memory of this computer, so it cannot run, whoever chose it. */
  overTotal?: boolean;
}

/** A model that is not used for the film (backend `mcp_bridge/models.py`, `waiting_model`): it is on the disk and waits
 * for its engine, or is probably too large here, so Automatic leaves it out, or both; or the film names one that is not
 * on the disk (`absent`). */
export interface WaitingModel {
  id: string;
  name: string;
  /** Chosen for the film: the app has no such model on this computer any more, or it is not downloaded. */
  absent?: "not-offered" | "not-installed";
  engineMissing?: EngineMissing;
  tooLarge?: TooLarge;
}

/** Shots with a vocal that the film's clips model cannot follow (backend `automatic.lip_sync_gap`). */
export interface LipSyncGap {
  shotIds: string[];
  /** The film's clips model; null when none is ready. */
  model: string | null;
  /** The film names it: Automatic did not pick it. */
  chosen: boolean;
  /** The model to use or to get; null when none that can lip-sync runs on this computer. */
  pick: ModelAdvicePick | null;
}

/** A job the catalogue ranks models for (backend `catalog/advice.py`). */
export type AdviceJob =
  | "pictures"
  | "pictures-look"
  | "clip-from-picture"
  | "clip-from-words"
  | "song"
  | "instrumental"
  | "sound"
  | "speech"
  | "voice-clone"
  | "speech-to-text"
  | "film-lead"
  | "picture-upscale"
  | "video-upscale";

/** One recommendation: the best model for a job on this computer, or a much faster one. */
export interface ModelAdvicePick {
  job: AdviceJob;
  pick: "best" | "faster";
  id: string;
  name: string;
  /** One line a person understands, from the catalogue. Shown through `adviceReason`. */
  reason: string;
  say?: Say;
  /** The rank rests on the maker's own figures or an older release. */
  thin: boolean;
  /** It runs here, with little memory to spare. */
  tight: boolean;
  /** Tight on a computer without a graphics card: it runs on the processor. */
  slow?: boolean;
  installed: boolean;
  sizeGb?: number | null;
  gated: boolean;
  /** Its engine is not installed yet; only one the app can install is ever recommended. */
  engineMissing?: EngineMissing | null;
  /** On the best pick that fits: a better-ranked model that is only a tight fit on this computer. */
  better?: { id: string; name: string } | null;
  seconds?: number | null;
  /** Set only when the licence limits (`limited`) or forbids (`no`) commercial use. */
  licence?: { name: string; commercial: "no" | "limited" } | null;
}
