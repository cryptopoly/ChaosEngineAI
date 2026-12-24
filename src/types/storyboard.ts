/** Storyboard project schema and API payloads (mirrors backend_service/storyboard/models.py). */

import type { JobProgress } from "./chat";
import type { Say } from "../utils/saidText";

/** The aspect ratio (called the export preset in the stored project). */
export type StoryboardExportPreset = "16:9" | "9:16" | "1:1" | "4:5" | "3:4";
export type StoryboardResolution = "480p" | "720p" | "1080p" | "1440p" | "2160p";
/** What a project's size reads as: a preset, another short side ("576p" for 1024x576) or "custom" (FU-213). */
export type StoryboardResolutionLabel = StoryboardResolution | `${number}p` | "custom";
export type StoryboardUpscale = "none" | "1440p" | "2160p";

export interface StoryboardDefaults {
  width: number;
  height: number;
  fps: number;
  /** Stills for Make and Make drafts; null is Automatic (the fastest installed model). */
  imageModel: string | null;
  /** Stills for the final pass on kept shots; null is Automatic (the best-quality installed model). */
  finalImageModel?: string | null;
  videoModel: string | null;
  voice: string | null;
  /** Schema 4: the music model (null is Automatic, "none" means the film has no music). */
  musicModel?: string | null;
  /** Schema 4: the sound effects model (null is Automatic, "none": the clips' own sound only). */
  soundModel?: string | null;
  /** Schema 4: the writer, the chat model the steps ask when the owner presses "Write for me" (null: the loaded one). */
  chatModel?: string | null;
  exportPreset: StoryboardExportPreset;
  resolution: StoryboardResolutionLabel;
}

/** One picture of a character or place (project format 3). */
export interface StoryboardRefImage {
  path: string;
  hash: string | null;
}

/**
 * Character lock field names (Storyboard UX audit 2026-11). The only place they are spelled: every use goes
 * through these constants, so a backend rename is a one-line change here.
 */
/** On a character: it appears in every shot unless a shot leaves it out. */
export const IN_EVERY_SHOT = "inEveryShot";
/** On a shot: ids of in-every-shot characters this shot leaves out. */
export const CAST_OUT = "castOut";
/** On a planned shot from the planner: the reference ids of the characters in it. */
export const PLANNED_CHARACTERS = "characters";

/** A picture made for a style, character or place (schema 4), kept until it is cleared; under `media/refs/<refId>/`. */
export interface StoryboardCandidate {
  id: string;
  path: string;
  hash: string | null;
  seed: number | null;
  model: string | null;
  /** How long it took to make, in seconds. */
  seconds: number | null;
  createdAt: number;
  /** `media/` paths given to the model as reference pictures (a character's: the picked style picture). */
  references?: string[];
}

/** A character, place or style: a name, a few words and up to four pictures (front, side, detail...). */
export interface StoryboardReference {
  id: string;
  name: string;
  description: string;
  images: StoryboardRefImage[];
  /** A style's main colours (`#rrggbb`), read from its pictures (S15). Empty for characters and places. */
  palette?: string[];
  /** A character in every shot (absent reads as false). */
  [IN_EVERY_SHOT]?: boolean;
  /** Schema 4: the words the candidates were made from. */
  prompt?: string;
  /** Schema 4: the pictures made for it (absent in older payloads: none). */
  candidates?: StoryboardCandidate[];
  /** Schema 4: the candidate in use, which is also `images[0]`; null when none is picked. */
  picked?: string | null;
  /** B1489, characters only: the voice id all their lines are spoken with; null or absent: picked when first spoken. */
  voice?: string | null;
  /** D0260, characters only: how they sound when the clip says their lines (age, sex, accent, tone, pace); null or
   * absent: read from their name and look. */
  voiceDescription?: string | null;
}

/** One line said aloud in a shot (B1489). `speaker` is a character id; null is the narrator (the film's voice). */
export interface StoryboardSpokenLine {
  id: string;
  text: string;
  speaker: string | null;
  /** The voice clip made from it (in `audio`), and the voice it was made with; null until spoken. */
  clipId: string | null;
  voiceUsed: string | null;
  /** D0260: spoken by a voice even when its speaker is in the picture ("Speak it with a voice instead"). */
  useVoice?: boolean;
}

/** A line as the ops take it: `speaker` a character id (or name), empty or null for the narrator. */
export interface StoryboardLineArg {
  id?: string;
  speaker?: string | null;
  text: string;
  useVoice?: boolean;
}

export interface StoryboardReferences {
  characters: StoryboardReference[];
  places: StoryboardReference[];
  /** The look of the film (S15); absent in projects saved before it. */
  styles?: StoryboardReference[];
}

export type StoryboardReferenceKind = "character" | "place" | "style";

/** How captions look when drawn into the picture (S15). */
export interface StoryboardCaptionLook {
  font: string | null;
  colour: string;
  position: "bottom" | "middle" | "top";
}

export type StoryboardLogoCorner = "top-left" | "top-right" | "bottom-left" | "bottom-right";
/** How style references reach the still model: as pictures when it takes them (auto), as words, or not at all. */
export type StoryboardStyleUse = "auto" | "words" | "off";

/**
 * How shots use the film's style (S15). The logo, its corner and the caption look are from the brand kit that was
 * dropped (review 2026-12-15): an old project keeps them as saved, and nothing sets or shows them any more.
 */
export interface StoryboardBrand {
  logo: StoryboardRefImage | null;
  logoCorner: StoryboardLogoCorner;
  captions: StoryboardCaptionLook;
  styleUse: StoryboardStyleUse;
}

/** The idea behind the film (S8). */
/** The shot list template the writer fills in (B1492): auto picks one from the brief and the song, none is free. */
export type StoryboardShotTemplateChoice = "auto" | "none" | "trailer" | "dialogue" | "music-video";

export interface StoryboardPlan {
  brief: string;
  filmSeconds: number | null;
  /** Absent from an older backend: Automatic. */
  template?: StoryboardShotTemplateChoice;
}

/** One line of the direction chat (kept with the project, not part of Undo). */
export interface StoryboardPlanMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  at: number;
}

export interface StoryboardTransition {
  type: "cut" | "crossfade";
  seconds: number;
}

export interface StoryboardTake {
  id: string;
  still: string | null;
  clip: string | null;
  hashes: Partial<Record<"still" | "clip", string>>;
  settings: Record<string, string | number | boolean | null>;
  measuredSeconds: number | null;
  createdAt: number;
  origin: "generate" | "upload" | "batch";
  basis: string | null;
  /** A quick draft or a full take; absent (an older project) reads as final. */
  renderPass?: StoryboardRenderPass;
  /** The clip's own sound, measured after it was made (B1491); absent or null: not measured yet. */
  sound?: StoryboardTakeSound | null;
  /** D0260: the lines the clip was made to say itself, and what speech-to-text heard in it; absent: none. */
  speech?: StoryboardClipSpeech | null;
  /** D0234: the picture check of its clip by a chat model that sees pictures; absent or null: not checked. */
  look?: StoryboardClipLook | null;
}

/** D0234: `ok` false when the check found a fault (`fault` says it); advice only. */
export interface StoryboardClipLook {
  ok: boolean;
  score: number | null;
  fault: string;
  model: string;
  frames: number;
}

/** D0260: `ok` null when no speech-to-text could check it here; `spans` seconds into the clip where speech was heard. */
export interface StoryboardClipSpeech {
  lines: Array<{ id: string; text: string }>;
  heard: string;
  wordError: number | null;
  ok: boolean | null;
  spans: Array<[number, number]>;
  tries: number;
}

/** A clip's own sound (B1491): its level and the held notes found in it (`music`: enough to be music). */
export interface StoryboardTakeSound {
  rmsDb: number | null;
  peakDb: number | null;
  heldNotes: number;
  music: boolean;
}

export type StoryboardRenderPass = "draft" | "final";
/** Schema 4: "draft" is the clip model's quick size, "full" the film's size. */
export type StoryboardClipSize = "draft" | "full";

export type StoryboardShotStatus = "idle" | "queued" | "running" | "done" | "failed" | "stale" | "missing";
export type StoryboardStartFrom = "generate" | "upload" | "previous-shot" | "text";

export interface StoryboardShot {
  id: string;
  order: number;
  title: string;
  status: StoryboardShotStatus;
  stillPrompt: string;
  motionPrompt: string;
  referenceImages: string[];
  startFrom: StoryboardStartFrom;
  endImage: string | null;
  /** Lip sync (D-103): the vocal clip (WAV or FLAC, under media/) the shot's clip follows. */
  vocalClip?: string | null;
  /** FU-373: where in the vocal file the clip starts, in seconds. */
  vocalStart?: number;
  /** The vocal is sung: singing wording and, by default, 3 takes kept by the sync score (D-110). */
  vocalSinging?: boolean;
  /** 1 to 4 takes; null = 3 for a sung vocal, 1 for speech. */
  vocalTakes?: number | null;
  seconds: number;
  seed: number | null;
  locked: boolean;
  trimIn: number;
  trimOut: number | null;
  speed: number;
  takes: StoryboardTake[];
  activeTake: string | null;
  transition: StoryboardTransition;
  nativeSoundDb: number;
  redo: boolean;
  /** Chosen for the final pass. */
  kept?: boolean;
  /** Schema 4: the size the shot's clip is made at (absent in older payloads: "draft"). */
  clipSize?: StoryboardClipSize;
  /** A picture held on screen for `seconds` (the Editor's pictures, D0224); absent in older projects. */
  holdStill?: boolean;
  /** In-every-shot characters this shot leaves out (absent reads as none). */
  [CAST_OUT]?: string[];
  /** Words said aloud in the shot (B1489); absent in older projects. */
  lines?: StoryboardSpokenLine[];
  /** B1491: the film plays the clip's own sound although music was found in it. */
  keepClipMusic?: boolean;
}

export interface StoryboardAudioSource {
  path: string;
  hash: string | null;
  measuredSeconds: number | null;
  clonedVoice: boolean;
  label: string;
}

export interface StoryboardAudioClip {
  id: string;
  kind: "music" | "sfx" | "voice" | "import";
  source: StoryboardAudioSource;
  anchor: { shotId: string; offset: number } | null;
  start: number | null;
  trimIn: number;
  trimOut: number | null;
  gainDb: number;
  fadeIn: number;
  fadeOut: number;
  duck: boolean;
  loop: boolean;
  status: "ok" | "missing";
  /** B1491: a scene's ambience bed (an effects clip), running until the end of `untilShot`. */
  role?: "ambience" | null;
  untilShot?: string | null;
}

export interface StoryboardExportSettings {
  aiLabel: { embedTag: boolean };
  loudnessLufs: number | null;
  /** Write the captions as an .srt next to the film. */
  captionsSrt: boolean;
  /** Draw the captions into the picture. */
  captionsBurn: boolean;
  /** Also write each audio lane as its own .wav. */
  stems: boolean;
  /** Scale the finished film up (lanczos) at the final encode; "none" keeps the project size. */
  upscale: StoryboardUpscale;
  /** How the film is scaled up: "fast" runs each shot through the AI upscaler (the Upscale add-on), "lanczos" is the
   * plain resize. Absent in projects saved before it, which stretch the plain way. */
  upscaleMethod?: "lanczos" | "fast";
  /** From the dropped brand kit: kept as an old project saved it, never set any more. */
  showLogo?: boolean;
  /** A title card before the first shot and an end card after the last, each `cardSeconds` long. */
  titleCard?: boolean;
  endCard?: boolean;
  /** Card text; empty means the project name. */
  titleText?: string;
  endText?: string;
  cardSeconds?: number;
  /** Colour matching and the film's finish (B1490). Absent in projects saved before it: the defaults apply. */
  colour?: StoryboardColourSettings;
  /** The film's sound layers (B1491). Absent in projects saved before it: the defaults apply. */
  sound?: StoryboardSoundSettings;
}

/** B1491: clip sound levelled, the dip under speech (dB), the ambience beds, and one volume per layer (dB). */
export interface StoryboardSoundSettings {
  levelClips: boolean;
  duckDb: number;
  ambience: boolean;
  dialogueDb: number;
  clipDb: number;
  ambienceDb: number;
  musicDb: number;
}

export type StoryboardColourMatch = "off" | "light" | "medium" | "strong";
export type StoryboardColourLook = "none" | "warm" | "cool" | "film" | "vivid";
export type StoryboardColourGrain = "off" | "fine" | "medium";

export interface StoryboardColourSettings {
  match: StoryboardColourMatch;
  look: StoryboardColourLook;
  grain: StoryboardColourGrain;
  /** A shot's chosen reference shot (by default the first shot of its scene). */
  shotRefs: Record<string, string>;
  /** Shots left unmatched. */
  shotsOff: string[];
}

/** `GET .../colour`: each film shot's scene and the shot it is matched to (null: not matched). */
export interface StoryboardColourShot {
  id: string;
  scene: number;
  sceneFirst: boolean;
  reference: string | null;
  off: boolean;
  chosen: string | null;
}

export interface StoryboardColourOverview {
  projectId: string;
  revision: number;
  shots: StoryboardColourShot[];
  scenes: number;
}

/** One caption. With `clipId` the times are seconds in that clip's source; without, seconds on the timeline. */
export interface StoryboardCaption {
  id: string;
  clipId: string | null;
  start: number;
  end: number;
  text: string;
}

/** `paused`: stopped between steps (Pause, or the app stopped while it ran) and keeps its remaining steps (S-M1). */
export type StoryboardBatchState = "queued" | "running" | "paused" | "done" | "failed" | "cancelled" | "interrupted";

export interface StoryboardBatchResult {
  shotId: string;
  kind: "still" | "clip";
  state: "queued" | "running" | "done" | "failed" | "skipped" | "cancelled";
  takeId: string | null;
  /** The raw error text (Technical details). */
  error: string | null;
  /** Why a failed step failed (`backend_service/storyboard/failure.py`); absent or null before codes were stored. */
  code?: StoryboardFailureCode | null;
  /** 1-based number of the variation this step makes (`more-stills` / `more-clips` batches); absent otherwise. */
  variation?: number | null;
  /** Variations: the take whose picture this clip starts from, fixed when the run started; null otherwise. */
  fromTake?: string | null;
  /** Variations: made at the draft size (true) or the full size (false); null otherwise. */
  draft?: boolean | null;
}

/** A failed step's stable code. A newer backend may send a code this list lacks: treat it as "unknown". */
export type StoryboardFailureCode =
  | "out-of-memory"
  | "model-missing"
  | "engine-missing"
  | "model-too-large"
  | "needs-nvidia"
  | "lipsync-model"
  | "download-blocked"
  | "video-tools-missing"
  | "size-over-cap"
  | "references-unsupported"
  | "no-prompt"
  | "disk-full"
  | "cancelled"
  | "unknown";

/** The one button a failure offers. */
export type StoryboardFailureAction = "smaller-size" | "open-models" | "install-video-tools" | "edit-shot" | "free-disk" | "retry";

/** A failed step for the app (`GET .../batches/{id}` `failures`, and `guide.failures` with `batchId`). */
export interface StoryboardFailure {
  shotId: string;
  kind: "still" | "clip";
  code: StoryboardFailureCode;
  /** One plain English sentence (the app shows its own translated text for the code). */
  message: string;
  action: StoryboardFailureAction;
  /** The raw error text. */
  error: string | null;
  /** `engine-missing`: the engine's name. */
  engine?: string;
  batchId?: string;
  /** The shot has an older take of this kind in the film: the new one failed. */
  older?: boolean;
  /** Set when the note can be taken off the shot: in `flow.checksKept`. */
  key?: string;
}

export interface StoryboardBatchRecord {
  id: string;
  what: StoryboardBatchWhat;
  force: boolean;
  /** A Make drafts run. */
  draft?: boolean;
  state: StoryboardBatchState;
  createdAt: number;
  finishedAt: number | null;
  results: StoryboardBatchResult[];
  /** S-M1: the last pause (epoch seconds), why it paused, the last resume and how many resumes. */
  pausedAt?: number | null;
  pauseReason?: "user" | "restart" | null;
  resumedAt?: number | null;
  resumes?: number;
}

/** A paused batch's bar data (`GET .../batches/{id}` `progress`). */
export interface StoryboardPausedProgress extends JobProgress {
  paused: true;
  pauseReason?: "user" | "restart" | null;
  totalSteps: number;
  step: number;
  remainingSteps: number;
  remaining: { still: number; clip: number };
  etaSeconds?: number;
  /** "clips": from steps this batch finished; "project": from other takes of this project. */
  etaBasis?: "clips" | "project";
}

/** One part of the attached song (S-M1). Labels: intro, outro, or a letter (parts that sound alike share it). */
export interface StoryboardSongSection {
  start: number;
  end: number;
  label: string;
  /** 0 to 1: how loud this part is within the song. */
  energy?: number | null;
}

/** The song a music video is cut to (S-M1). */
export interface StoryboardSong {
  path: string;
  hash: string | null;
  title: string;
  seconds: number;
  bpm: number | null;
  beats: number[];
  sections: StoryboardSongSection[];
  lyrics: string[];
  /** The music clip it put on the mixer, or null. */
  clipId: string | null;
  libraryId: string | null;
  /** The analysis is an estimate. */
  rough: boolean;
  note: string;
  analysedAt: number;
  /** The last "Give each shot its vocal" run, per shot (audit change 3); absent or null before one. */
  coverage?: StoryboardVocalCoverage | null;
}

/** Why a shot is not lip-synced (`backend_service/storyboard/coverage.py` `SKIP_CODES`). */
export type StoryboardLipSyncReason =
  | "other-speed"
  | "locked"
  | "outside-song"
  | "too-short"
  | "too-long"
  | "no-singing"
  | "not-assigned";

/** The fix a coverage row offers (null: nothing to fix, the shot plays as an ordinary clip). */
export type StoryboardLipSyncFix = "real-speed" | "unlock" | "lengthen" | "shorten" | "assign-vocals" | "make-lipsync";

/** synced: the clip follows the vocal; waiting: it has a vocal, no current clip; skipped: a reason code; unassigned: no vocal given yet. */
export type StoryboardLipSyncState = "synced" | "waiting" | "skipped" | "unassigned";

/** The stored record of one lip-sync run (`project.song.coverage`). */
export interface StoryboardVocalCoverage {
  source: "stem" | "song";
  at: number;
  shots: { shotId: string; code: StoryboardLipSyncReason | null; message: string; songStart: number; length: number }[];
}

/** One row of the coverage table (`guide.coverage.shots`). */
export interface StoryboardLipSyncRow {
  shotId: string;
  number: number;
  /** Song seconds the shot covers. */
  songStart: number;
  songEnd: number;
  seconds: number;
  state: StoryboardLipSyncState;
  /** null when the shot has a vocal. */
  code: StoryboardLipSyncReason | null;
  message: string;
  fix: StoryboardLipSyncFix | null;
  /** The lip-sync length rule for this shot: at least 2 s, at most 8 s less its lead-in. */
  minSeconds: number;
  maxSeconds: number;
}

/** Lip-sync coverage, read live from the shots and the stored record (null without a song). */
export interface StoryboardLipSyncCoverage {
  source: "stem" | "song" | null;
  at: number | null;
  counts: Record<StoryboardLipSyncState, number> & { total: number; sings: number };
  shots: StoryboardLipSyncRow[];
}

export interface StoryboardSize {
  width: number;
  height: number;
}

/** What one take was made at (audit change 2). Sizes are null when not recorded (uploads, old takes). */
export interface StoryboardTakeQuality {
  pass: StoryboardRenderPass;
  draft: boolean;
  still: StoryboardSize | null;
  clip: (StoryboardSize & { fps?: number }) | null;
  /** The half no longer matches the project's format (a final at another size or rate, a draft at another shape). */
  stillStale: boolean;
  clipStale: boolean;
  /** Schema 4 (WP5): each half called a draft or full size by the size it recorded; null for a half the take lacks. */
  stillSize?: StoryboardClipSize | null;
  clipSize?: StoryboardClipSize | null;
  /** Its clip was made at the full size of the film when that was smaller (D0306). */
  smaller?: boolean;
}

export interface StoryboardQuality {
  /** The film's size and rate. */
  target: StoryboardSize & { fps: number };
  /** Half size before a model's minimum side; a draft take records its real size. */
  draftSize: StoryboardSize;
  /** Shots whose active take is a draft. */
  draftShots: string[];
  /** Shots whose active take no longer matches the format. */
  staleShots: string[];
  /** takes[shotId][takeId]. */
  takes: Record<string, Record<string, StoryboardTakeQuality>>;
  /** Schema 4 (WP5): the size a draft clip is made at (the clip model's quick size). */
  draftClipSize?: StoryboardSize;
  /** Schema 4 (WP5): the size of each shot's clip in use, by shot id; null with no clip in the film. */
  clipSizes?: Record<string, StoryboardClipSize | null>;
  /** Schema 4 (WP5): shots set to Full size whose clip in the film is a draft. */
  smallClips?: string[];
  /** Shots whose clip in the film was made at the full size of a smaller film, with the clip's size (D0306). */
  smallerClips?: ({ shotId: string } & StoryboardSize)[];
}

export type StoryboardReadinessCode =
  | "no-shots"
  | "no-clips"
  | "failed-shots"
  | "font-letters"
  | "font-order"
  | "missing-clips"
  | "drafts"
  | "stale-shots"
  | "lipsync-waiting"
  | "lipsync-gap"
  | "song-length"
  | "song-lines"
  | "clip-sound-audible"
  | "format"
  | "lipsync-coverage"
  | "lipsync-no-singing"
  | "clip-sound-muted";

/** An action code a readiness item or a stage maps to its button. */
export type StoryboardGuideAction =
  | "attach-song"
  | "open-cast"
  | "cut-plan"
  | "plan-shots"
  | "open-storyboard"
  | "watch-batch"
  | "resume-batch"
  | "retry-failed"
  | "make-drafts"
  | "make-missing"
  | "make-final"
  | "choose-final"
  | "make-clips"
  | "remake-stale"
  | "assign-vocals"
  | "make-lipsync"
  | "open-coverage"
  | "open-mixer"
  | "make-score"
  | "open-style"
  | "open-shots"
  | "make-pictures"
  | "open-check"
  | "export"
  | "song-lines-out"
  | StoryboardLipSyncFix;

export interface StoryboardReadinessItem {
  code: StoryboardReadinessCode;
  message: string;
  shotIds: string[];
  action: StoryboardGuideAction | null;
  /** Numbers behind the sentence (sizes, seconds, counts, `reason` of a lip-sync gap). */
  data: Record<string, number | string>;
}

/** Ready to export? (audit change 6). `ready` is false only when something stops the export. */
export interface StoryboardReadiness {
  ready: boolean;
  stops: StoryboardReadinessItem[];
  worthFixing: StoryboardReadinessItem[];
  forInfo: StoryboardReadinessItem[];
}

/** The steps of the flow (schema 4), in order; `song` and `lipsync` only for a film cut to a song. */
export type StoryboardStageId = "overview" | "song" | "style" | "cast" | "shots" | "pictures" | "clips" | "lipsync" | "timeline" | "export";
export type StoryboardStageStatus = "not-started" | "in-progress" | "done" | "needs-attention";

/** The step bar's short status line as a code and its numbers (`backend_service/storyboard/stages.py`). */
export type StoryboardStageShortCode =
  | "todo"
  | "done"
  | "picked"
  /** Cast: `n` of the `total` characters are in the shots, each with its picture. */
  | "in-film"
  | "pick-one"
  | "skipped"
  | "no-cast"
  | "count"
  | "shots"
  | "length"
  | "blank"
  | "no-music"
  | "no-music-yet"
  | "music-in"
  | "song-in"
  | "stops"
  | "exported"
  /** Exported, but `n` shots had no clip and were left out (review m10). */
  | "exported-part"
  /** A batch is making this step's pictures or clips, or is paused with some left: `n` of `total` made so far
   * (design review M2). The step is current while it is. */
  | "making"
  | "paused"
  /** Overview: shots exist but the brief has no words (D0290); not done. */
  | "no-brief";

export interface StoryboardStageShort {
  code: StoryboardStageShortCode;
  /** count, picked: done so far; shots: how many shots; blank, stops, exported-part: how many. */
  n?: number;
  /** count, picked: out of how many. */
  total?: number;
  /** shots, length: the shots' total seconds. */
  seconds?: number;
  /** length: the film's length in seconds. */
  target?: number;
}

export interface StoryboardStage {
  id: StoryboardStageId;
  /** false: hidden for this project (no song: song and lipsync). */
  applies: boolean;
  optional: boolean;
  status: StoryboardStageStatus;
  /** The one-sentence next step, in English. */
  message: string;
  /** The same sentence as a key (`filmSteps.line` in studio.json) with its numbers (absent from an older backend). */
  say?: { key: string; [value: string]: string | number };
  action: StoryboardGuideAction | null;
  /** The step bar's short status line (absent from an older backend). */
  short?: StoryboardStageShort;
}

/** The stage rail (audit changes 1 and 9); `current` is null when every stage is done. */
export interface StoryboardStages {
  current: StoryboardStageId | null;
  stages: StoryboardStage[];
}

/** The guide block on every project payload and `GET .../guide` (`backend_service/storyboard/guide.py`). */
export interface StoryboardGuide {
  quality: StoryboardQuality;
  coverage: StoryboardLipSyncCoverage | null;
  failures: StoryboardFailure[];
  readiness: StoryboardReadiness;
  stages: StoryboardStages;
  /** Each shot's effective cast (reference ids: its ticked ones, then the in-every-shot characters it keeps). */
  cast: Record<string, string[]>;
  /** The film's length three ways (`guide.film_length`); optional only so older fixtures type-check. */
  length?: StoryboardFilmLength;
  /** Spoken lines that still run past their shot or past the film's end (D0257); optional for older fixtures. */
  lines?: StoryboardLinesLate;
  /** Shots whose clip was made from words alone while the film has cast or style pictures (B1525 fix D). */
  noPicture?: string[];
  /** Shots of an older film whose picture may not match the words or the picture model any more (`deps.picture_unsure`). */
  unsurePictures?: string[];
  /** D0260: shots whose clip was heard not to say its lines, even after one remake. */
  unheard?: string[];
  /** B1548: what an export of the film now would write, to compare with the key an export recorded. */
  filmKey?: string;
  /** Whether anything an export would write now was generated (VID-06); without that its file has no AI tag. */
  machineGenerated?: boolean | null;
  /** ST-15: title cards with no title to show; null or missing when none. */
  titleAsk?: StoryboardTitleAsk | null;
}

/** `pastShot`: shots whose lines run on past the shot; `pastEnd`: lines that run past the film's end, cut off there. */
export interface StoryboardLinesLate {
  pastShot: string[];
  pastEnd: number;
  cutSeconds: number;
}

/** The film's name only says what is being made ("A 20 second trailer"): the cards that would show it, and whether one
 * does now (`on`) or the brief asks for them and they wait for a title. */
export interface StoryboardTitleAsk {
  cards: Array<"titleCard" | "endCard">;
  on: boolean;
}

/** What an export writes now (ready shots plus the title and end cards), the shots' own seconds, and the length asked. */
export interface StoryboardFilmLength {
  made: number;
  /** The title and end cards' part of `made` (ST-14); optional for older fixtures. */
  cards?: number;
  planned: number;
  asked: number | null;
  /** The shots the export leaves out: no playable clip yet. */
  leftOut: string[];
}

/** Where one card sits on the freestyle board, in board pixels at zoom 1 (S-M2). */
export interface StoryboardBoardPos {
  x: number;
  y: number;
}

export interface StoryboardBoard {
  pos: Record<string, StoryboardBoardPos>;
}

/** The step a project reopens on: a step of the flow, or the Board (`freestyle`) or the Editor. */
export type StoryboardFlowStep = "overview" | "style" | "cast" | "shots" | "pictures" | "clips" | "timeline" | "export" | "freestyle" | "editor";

/** Schema 4: the step last open, and the optional steps the owner chose to skip. */
export interface StoryboardFlow {
  step: StoryboardFlowStep | null;
  styleSkipped: boolean;
  castSkipped: boolean;
  /** "Do the rest for me": the candidate, take and music clip ids the run picked by itself ("Writer's pick"). */
  writerPicks?: string[];
  /** Shot list checks kept as they are (B1488): `code:shot id` keys. */
  checksKept?: string[];
}

export interface StoryboardProject {
  schemaVersion: number;
  revision: number;
  id: string;
  name: string;
  createdAt: number;
  defaults: StoryboardDefaults;
  references: StoryboardReferences;
  /** S8 and S15; absent in projects saved before them. */
  plan?: StoryboardPlan;
  brand?: StoryboardBrand;
  planChat?: StoryboardPlanMessage[];
  /** The lead's shot list before it is used or discarded: kept with the project, so a reload does not lose it. */
  proposal?: StoryboardKeptProposal | null;
  /** S-M1: the song the film is cut to; absent or null when none. */
  song?: StoryboardSong | null;
  /** S-M2: the freestyle board's card positions (shot or reference id to board pixels); absent in older projects. */
  board?: StoryboardBoard;
  /** D0224: made from "Edit my own files" (opens on the Editor tab), and the project this one is a variant of. */
  editor?: boolean;
  variantOf?: string | null;
  /** Schema 4: where the owner is in the step flow (not part of Undo); absent in older payloads. */
  flow?: StoryboardFlow;
  shots: StoryboardShot[];
  audio: StoryboardAudioClip[];
  export: StoryboardExportSettings;
  captions: StoryboardCaption[];
  batches: StoryboardBatchRecord[];
  undoStack: number[];
  redoStack: number[];
}

export interface StoryboardShotSpan {
  id: string;
  start: number;
  end: number;
  duration: number;
  source_in: number;
  source_out: number;
  transition_type: string;
  transition_seconds: number;
  measured: boolean;
  ready: boolean;
}

export interface StoryboardAudioSpan {
  id: string;
  start: number;
  duration: number;
  trim_in: number;
  end: number;
}

export interface StoryboardTimeline {
  total: number;
  shots: StoryboardShotSpan[];
  audio: StoryboardAudioSpan[];
  problems: string[];
}

/** What every project route answers: the project, its computed timeline and the guide block. */
export interface StoryboardProjectPayload {
  project: StoryboardProject;
  timeline: StoryboardTimeline;
  /** Optional only so older fixtures type-check; the backend always sends it. */
  guide?: StoryboardGuide;
  /** The ops Undo and Redo would replay now (STUDIO-14); optional for older fixtures. */
  stackOps?: StoryboardStackOps;
}

/** The op names at the top of the undo and redo stacks, or null. */
export interface StoryboardStackOps {
  undo: string | null;
  redo: string | null;
}

export type StoryboardListRow =
  | { id: string; name: string; revision: number; shots: number; createdAt: number; variantOf?: string | null; error?: undefined }
  | { id: string; error: string; name?: undefined; revision?: undefined; shots?: undefined; createdAt?: undefined };

/** `final`: the kept shots again with the quality model, then their clips. */
export type StoryboardBatchWhat = "still" | "clip" | "both" | "final" | "redo-clip" | "redo-still" | "more-stills" | "more-clips";

/** How many variations one request makes per shot (`more-stills` / `more-clips`). */
export type VariationCount = 1 | 2 | 4;

export interface StoryboardBatchStatus {
  batch: StoryboardBatchRecord;
  revision: number;
  /** Where the run is, elapsed seconds, and time left when earlier steps give a basis; a paused batch gives its
   *  remaining steps instead (S-M1). */
  progress?: import("./chat").JobProgress | StoryboardPausedProgress | null;
  /** Each failed step as a code, a sentence, an action and the raw text (audit change 5). */
  failures?: StoryboardFailure[];
}

export type StoryboardRenderState = "running" | "done" | "failed" | "cancelled" | "interrupted";

/** One render job as the backend describes it (`RenderJob.describe`). */
export interface StoryboardRenderJob {
  renderId: string;
  projectId: string;
  preview: boolean;
  state: StoryboardRenderState;
  /** 0 to 1. */
  progress: number;
  /** The assembler's current stage: shots, join, measure or mix. */
  message: string;
  /** Project-relative path of the finished film (`exports/...`), when done. */
  file?: string;
  error?: string;
  /** The shot that stopped the export, with its place and title then; `unreadable`: nothing of its file could be read. */
  failedShot?: { id: string; number: number; title: string; unreadable: boolean };
  /** Epoch seconds. */
  startedAt?: number;
  /** Files written next to the film (project-relative): the caption file and the lane stems. */
  extras?: string[];
  warnings?: string[];
  /** An interrupted, failed or cancelled render can be started again; finished shots are reused. */
  resumable?: boolean;
  shotsReady?: number;
  shotsTotal?: number;
  /** A finished export: the film's key, length and ready shots when it was written (B1548). */
  filmKey?: string;
  filmSeconds?: number;
  shotCount?: number;
}

/** Waveform peaks of one project file: 0 to 1 per bucket (empty when the file has no sound). */
export interface StoryboardPeaks {
  peaks: number[];
  durationS: number;
}

export interface StoryboardShotFields {
  title?: string;
  stillPrompt?: string;
  motionPrompt?: string;
  referenceImages?: string[];
  startFrom?: StoryboardStartFrom;
  seconds?: number;
  seed?: number | null;
  trimIn?: number;
  trimOut?: number | null;
  speed?: number;
  transition?: StoryboardTransition;
  nativeSoundDb?: number;
  vocalStart?: number;
  vocalSinging?: boolean;
  vocalTakes?: number | null;
  [CAST_OUT]?: string[];
  lines?: StoryboardLineArg[];
  keepClipMusic?: boolean;
}

export interface StoryboardAudioFields {
  anchor?: { shotId: string; offset: number };
  start?: number;
  trimIn?: number;
  trimOut?: number;
  gainDb?: number;
  fadeIn?: number;
  fadeOut?: number;
  duck?: boolean;
  loop?: boolean;
  label?: string;
}

/** Arguments per op name (backend_service/storyboard/ops.py). */
export interface StoryboardOpArgs {
  edit_project: { name?: string; defaults?: Partial<StoryboardDefaults>; export?: Record<string, unknown> };
  /** `image` and `images` take local paths, `upload:` handles, or a `media/` path of this project (a shot still). */
  add_reference: { kind: StoryboardReferenceKind; name?: string; description?: string; image?: string; images?: string[]; [IN_EVERY_SHOT]?: boolean };
  /** `image` replaces every picture; `addImage` appends one (four at most); `removeImage` drops one by position; `palette` trims a style's colours. */
  edit_reference: { refId: string; name?: string; description?: string; image?: string; addImage?: string; removeImage?: number; palette?: string[]; [IN_EVERY_SHOT]?: boolean; voice?: string; voiceDescription?: string };
  remove_reference: { refId: string };
  add_shot: StoryboardShotFields & { index?: number };
  edit_shot: StoryboardShotFields & { shotId: string };
  remove_shot: { shotId: string };
  reorder: { order: string[] };
  lock: { shotId: string; locked?: boolean };
  pick_take: { shotId: string; takeId: string };
  /** Take these takes out of the shot (never the take in use); one Undo brings them back. */
  remove_takes: { shotId: string; takeIds: string[] };
  mark_redo: { shotId: string; redo?: boolean };
  set_kept: { shotId: string; kept?: boolean };
  import_take: { shotId: string; clip?: string; still?: string };
  /** The picture a clip should end on (LTX-2 models only); `image` is a path, an `upload:` handle or a project `media/` path, empty or absent clears it. */
  set_end_image: { shotId: string; image?: string | null };
  set_vocal_clip: { shotId: string; audio?: string | null };
  /** Film these shots without lip sync; one Undo brings their vocals back. */
  clear_vocals: { shotIds: string[] };
  relink: { id: string; path: string };
  add_audio: StoryboardAudioFields & {
    kind: StoryboardAudioClip["kind"];
    path: string;
    clonedVoice?: boolean;
  };
  edit_audio: StoryboardAudioFields & { clipId: string };
  remove_audio: { clipId: string };
  set_captions: { clipId?: string | null; cues: { start: number; end: number; text: string }[] };
  add_caption: { start: number; end: number; text: string; clipId?: string | null };
  edit_caption: { captionId: string; start?: number; end?: number; text?: string };
  remove_caption: { captionId: string };
  /** S8: the brief and the length aimed for. */
  set_plan: { brief?: string; filmSeconds?: number; clearFilmSeconds?: boolean; template?: StoryboardShotTemplateChoice };
  /** S8: planned shots in one step (one Undo); up to 500 (a cut plan). */
  apply_plan: { mode: "replace" | "append"; shots: StoryboardPlannedShot[] };
  /** S-M1: change the attached song by hand (sections, lyrics, tempo, title). */
  edit_song: { title?: string; bpm?: number; clearBpm?: boolean; sections?: StoryboardSongSection[]; lyrics?: string[] };
  /** S-M1: take the song off the project (and, by default, its mixer clip). */
  clear_song: { removeClip?: boolean };
  /** S-M2: move freestyle board cards (shot or reference ids), one Undo. */
  place_cards: { positions: Record<string, StoryboardBoardPos> };
  /** D0224: videos, pictures and sound files (paths or `upload:` handles) in one step (one Undo): a shot per video or
   * picture (pictures held for `pictureSeconds`), music clips after the music already there. */
  add_media: { paths: string[]; index?: number; pictureSeconds?: number; names?: (string | null)[] };
  /** D0224: split a shot in two at a second of its source (a picture: of its length). */
  split_shot: { shotId: string; at: number };
  /** S-M2: a picture (path, `upload:` handle) as a new shot with that still as its take, placed on the board; one Undo. */
  board_add_shot: { still: string; title?: string; index?: number; x?: number; y?: number };
  /** S8: the direction chat's changes in one step (one Undo). */
  plan_changes: StoryboardPlanChanges;
  add_plan_message: { role: "user" | "assistant"; text: string };
  clear_plan_chat: Record<string, never>;
  /** The lead's shot list, kept with the project until it is used (`apply_plan`) or discarded. Not in Undo. */
  keep_proposal: { proposal: StoryboardKeptProposal };
  drop_proposal: Record<string, never>;
  /** The last step of making a project: Undo never goes back past it. */
  start_undo_here: Record<string, never>;
  /** S15: how shots use the film's style (the logo and caption look of the old brand kit are no longer set). */
  set_brand: {
    styleUse?: StoryboardStyleUse;
  };
  /** Schema 4: use this candidate as the reference's picture (first in `images`); no `candidateId` un-picks. */
  pick_candidate: { refId: string; candidateId?: string | null };
  /** Schema 4: take candidates out; no `candidateIds`: every one but the picked one ("Clear the others"). One Undo. */
  discard_candidates: { refId: string; candidateIds?: string[] | null };
  /** Schema 4: the step last open and the skipped steps. Not part of Undo. */
  set_flow: { step?: StoryboardFlowStep | null; styleSkipped?: boolean; castSkipped?: boolean; checksKept?: string[] };
  /** Schema 4: the size each shot's clip is made at; no `shotIds`: every shot. */
  set_clip_size: { size: StoryboardClipSize; shotIds?: string[] | null };
  /** Schema 4: a new shot after `shotId` that starts from its last frame, same cast, size and (by default) length. */
  extend_shot: { shotId: string; seconds?: number | null; title?: string | null; motionPrompt?: string | null };
  /** Schema 4: who is in a shot (character ids); an in-every-shot character left off is left out of this shot. */
  set_shot_cast: { shotId: string; characters: string[] };
  set_lines: { shotId: string; lines: StoryboardLineArg[] };
  set_voices: { voices: Record<string, string | null> };
  /** D0260: lines the clip would say, spoken by a voice instead (or back to the clip with `useVoice: false`). */
  line_voice: { shotId: string; lineIds: string[]; useVoice?: boolean };
  /** Schema 4: many shots' lengths in one step (one Undo), 0.5 to 60 s each. */
  set_lengths: { seconds: Record<string, number> };
  /** WP3: the characters the writer suggested, in one Undo; at most one becomes in every shot. */
  add_characters: { characters: { name: string; description?: string; inEveryShot?: boolean; voiceDescription?: string }[]; tickNamed?: boolean };
  /** WP3: a picture of your own (path, `upload:` handle or `media/` path) as a candidate; not undoable. */
  add_own_candidate: { refId: string; source: string };
}

/** The person's "Run anyway" for the film's too large picture or clip model. It names what it was given for: that model at
 * that picture size and, for clips, up to that length (the film's longest shot). The backend uses it for nothing else. */
export interface StoryboardRunAnyway {
  kind: "image" | "video";
  model: string;
  width: number;
  height: number;
  seconds?: number;
}

/** `POST .../candidates`: make `count` (1 to 10) candidate pictures of one reference. */
export interface StoryboardCandidateRequest {
  refId: string;
  count?: number;
  /** null or absent: the reference's own `prompt`, else its description. */
  prompt?: string | null;
  /** null or absent: the project's picture model. */
  model?: string | null;
  /** The person's "Run anyway" for a picture model that is probably too large, for this job only. */
  runAnyway?: StoryboardRunAnyway | null;
  revision?: number | null;
}

/** One candidate request (`backend_service/storyboard/candidates.py`); `made` lists the candidate ids added so far. */
export interface StoryboardCandidateJob {
  id: string;
  projectId: string;
  refId: string;
  kind: StoryboardReferenceKind;
  count: number;
  prompt: string;
  model: string | null;
  /** `media/` paths given to the model as reference pictures (a character's: the picked style picture). */
  references: string[];
  state: "queued" | "running" | "done" | "failed" | "cancelled";
  made: string[];
  error: string | null;
  /** The same refusal for lack of memory as a key and figures, for `memoryRefusalText`. */
  errorSay?: unknown;
  createdAt: number;
  finishedAt: number | null;
  /** WP2: the model's name, a note when the style went in as words only, the size, the price and the start. */
  modelName?: string | null;
  note?: string | null;
  width?: number | null;
  height?: number | null;
  estimate?: StoryboardCandidateEstimate | null;
  startedAt?: number | null;
}

/** WP2: the time a candidate job takes: this project's own times with the model, else the catalogue's. */
export interface StoryboardCandidateEstimate {
  seconds: number;
  perPicture: number;
  basis: "measured" | "estimated";
}

/** A shot the chat model proposed (S8). */
export interface StoryboardKeptProposal {
  shots: StoryboardPlannedShot[];
  note: string;
  model: string;
  seconds: number;
  sawPictures: boolean;
  /** The longest shot it was written with, and why: memory at the film's size, or the clip model's limit. */
  shotCap?: number | null;
  capReason?: "memory" | "model" | null;
}

export interface StoryboardPlannedShot {
  title: string;
  stillPrompt: string;
  motionPrompt: string;
  seconds: number;
  referenceImages?: string[];
  /** A cut plan sets the out point so the clip ends on the music (S-M1). */
  trimOut?: number | null;
  /** The planner's characters for this shot (reference ids); applied as the shot's references. */
  [PLANNED_CHARACTERS]?: string[];
  /** In-every-shot characters this shot leaves out (the planner or cut plan sets it). */
  [CAST_OUT]?: string[];
  /** Words said aloud (B1489): the planner's lines, `speaker` a character id or null for the narrator. */
  lines?: StoryboardLineArg[];
}

/** `POST .../cut-plan`: shots cut to the song; apply with `apply_plan` (mode replace). */
export interface StoryboardCutPlan {
  shots: StoryboardPlannedShot[];
  mode: "replace";
  totalSeconds: number;
  clipSeconds: number;
  clipSecondsSource: "model" | "request" | "default";
  videoModel: string | null;
  sections: (StoryboardSongSection & { shots: number })[];
  note: string;
  /** The note as keys and figures, one per sentence (`cutNote` words them); an older backend sends none. */
  noteSay?: Say[];
  rough: boolean;
}

/** What `POST .../song` found in the audio. */
export interface StoryboardSongAnalysis {
  seconds: number;
  bpm: number | null;
  beats: number;
  sections: StoryboardSongSection[];
  rough: boolean;
  note: string;
}

/** What `POST .../song/vocals` did (FU-371): shots that got their slice of the vocal, and why the others did not. */
export interface StoryboardSongVocals {
  source: "stem" | "song";
  attached: number;
  /** `reason` is the plain sentence, `code` the machine-readable reason. */
  skipped: { shotId: string; number: number; code: StoryboardLipSyncReason; reason: string; songStart: number; length: number }[];
  /** Cuts moved to phrase starts (with a stem). */
  snapped?: number;
  /** The coverage table after the run (also in the payload's `guide.coverage`). */
  coverage?: StoryboardLipSyncCoverage | null;
}

export interface StoryboardPlanChanges {
  edits: ({ shotId: string } & Partial<Omit<StoryboardPlannedShot, "referenceImages">>)[];
  add: (StoryboardPlannedShot & { after: string | null })[];
  remove: string[];
}

export type StoryboardOpName = keyof StoryboardOpArgs;
