/** Pure rules for the Speak and Voices screens: which model runs, whether the style box is usable. */

import i18next from "i18next";
import type { VoiceEntry, VoiceErrorAction, VoiceModelRow, VoiceSliderRange } from "../../../types";

export const DESIGN_VOICE_ID = "design";
export const MAX_SPEAK_CHARS = 200_000;
/** One request carries at most this much text (the backend limit). */
export const MAX_REQUEST_CHARS = 20_000;

/** Style chips: the label key and the instruction sent to the model (empty clears the box). */
export const STYLE_CHIPS: Array<{ id: string; instruction: string }> = [
  { id: "neutral", instruction: "" },
  { id: "angry", instruction: "Speak in an angry tone." },
  { id: "sad", instruction: "Speak in a sad, quiet tone." },
  { id: "excited", instruction: "Speak in an excited, energetic tone." },
  { id: "whisper", instruction: "Speak in a soft whisper." },
  { id: "calm", instruction: "Speak in a calm, relaxed tone." },
];

export type VoiceFilter = "all" | "recommended" | "quick" | "natural" | "cloned" | "designed";

/** What a voice costs to run, for the card chip, the cost line and the Models rows. Never a guess: an unmeasured model says so. */
export type CostLabel =
  | { kind: "kokoro" }
  | { kind: "measured"; downloadGb: number; peakGb: number; secondsPer10s: number; coldStartS: number | null; measuredOn: string }
  | { kind: "unmeasured"; downloadGb: number };

const oneDecimal = (value: number) => Math.round(value * 10) / 10;

/** The cost of ``model``; a null model is a quick (Kokoro) voice, part of the voice pack. */
export function costLabel(model: VoiceModelRow | null): CostLabel {
  if (!model) return { kind: "kokoro" };
  const est = model.estimates;
  if (est && est.basis === "measured" && est.peakGb != null && est.secondsPer10sAudio != null) {
    return {
      kind: "measured",
      downloadGb: model.sizeGb,
      peakGb: oneDecimal(est.peakGb),
      secondsPer10s: oneDecimal(est.secondsPer10sAudio),
      coldStartS: est.coldStartSeconds != null ? oneDecimal(est.coldStartSeconds) : null,
      measuredOn: est.measuredOn ?? "",
    };
  }
  return { kind: "unmeasured", downloadGb: model.sizeGb };
}

/**
 * The model that will run, mirroring the backend (``voice_speak._pick_custom``): an installed model first, then the
 * style-capable one, then the smaller. Typing in the style box never changes it, so there is no reload mid-session;
 * the 0.6B CustomVoice runs only when it is the only one installed (it is no quicker, FU-148).
 */
export function chooseModel(voice: VoiceEntry | null, models: VoiceModelRow[], preferredKey = ""): VoiceModelRow | null {
  if (!voice || voice.kind === "builtin") return null;
  const rows = voice.models.map((key) => models.find((m) => m.key === key)).filter((m): m is VoiceModelRow => Boolean(m));
  // A cloning or design model the person picked, when it is downloaded.
  const choosable = voice.kind === "clone" || voice.kind === "design";
  const preferred = choosable ? rows.find((m) => m.key === preferredKey && m.installed) : undefined;
  if (preferred) return preferred;
  // Designed voices: the first installed design model in catalog order (the backend does the same).
  if (voice.kind === "design") return rows.find((m) => m.installed) ?? rows[0] ?? null;
  const rank = (m: VoiceModelRow) => [m.capabilities.style ? 0 : 1, m.sizeGb] as const;
  const sort = (list: VoiceModelRow[]) =>
    [...list].sort((a, b) => {
      const [ax, as] = rank(a);
      const [bx, bs] = rank(b);
      return ax - bx || as - bs;
    });
  const installed = rows.filter((m) => m.installed);
  return sort(installed.length > 0 ? installed : rows)[0] ?? null;
}

/** The downloaded cloning models for a cloned voice; the Speak screen offers a choice when there are two or more. */
export function installedCloneModels(voice: VoiceEntry | null, models: VoiceModelRow[]): VoiceModelRow[] {
  if (!voice || voice.kind !== "clone") return [];
  return voice.models
    .map((key) => models.find((m) => m.key === key))
    .filter((m): m is VoiceModelRow => Boolean(m && m.installed));
}

/** The downloaded design models (Qwen3-TTS VoiceDesign, VoxCPM2); the Speak screen offers a choice when there are two. */
export function installedDesignModels(voice: VoiceEntry | null, models: VoiceModelRow[]): VoiceModelRow[] {
  if (!voice || voice.kind !== "design") return [];
  return voice.models
    .map((key) => models.find((m) => m.key === key))
    .filter((m): m is VoiceModelRow => Boolean(m && m.installed));
}

export interface StyleState {
  /** Whether the style box can be edited. */
  enabled: boolean;
  /** Why it cannot, in a key the screen translates. */
  reason: "builtin" | "clone" | "smallModel" | "tags" | "expression" | "none";
  /** A model to download to unlock style (preset voices only). */
  unlockWith: VoiceModelRow | null;
}

/**
 * Style is usable for a design voice (the box is its description), for a preset when a style model is installed, and
 * for a cloned voice on VoxCPM2 (its steered mode). Chatterbox-Turbo and Orpheus take tags in the text instead;
 * Chatterbox V3 takes the Expression slider. ``model`` is the model that will run (``chooseModel``).
 */
export function styleState(voice: VoiceEntry | null, models: VoiceModelRow[], model: VoiceModelRow | null = null): StyleState {
  if (!voice) return { enabled: false, reason: "none", unlockWith: null };
  if (voice.kind === "builtin") return { enabled: false, reason: "builtin", unlockWith: null };
  if (voice.kind === "clone") {
    if (model?.family === "voxcpm2") return { enabled: true, reason: "none", unlockWith: null };
    return { enabled: false, reason: "clone", unlockWith: null };
  }
  if (voice.kind === "design") return { enabled: true, reason: "none", unlockWith: null };
  if (voice.family === "chatterbox-turbo" || voice.family === "orpheus") return { enabled: false, reason: "tags", unlockWith: null };
  if (voice.family === "chatterbox") return { enabled: false, reason: "expression", unlockWith: null };
  const styled = voice.models.map((key) => models.find((m) => m.key === key)).filter((m): m is VoiceModelRow => Boolean(m && m.capabilities.style));
  if (styled.some((m) => m.installed)) return { enabled: true, reason: "none", unlockWith: null };
  return { enabled: false, reason: "smallModel", unlockWith: styled[0] ?? null };
}

export interface ModelNote {
  /** The model that runs, or null for a built-in voice (part of the voice pack). */
  model: VoiceModelRow | null;
  /** The model must be downloaded before Generate works. */
  needsDownload: boolean;
  downloading: boolean;
}

export function modelNote(voice: VoiceEntry | null, models: VoiceModelRow[], preferredKey = ""): ModelNote {
  const model = chooseModel(voice, models, preferredKey);
  return {
    model,
    needsDownload: Boolean(voice && voice.kind !== "builtin" && (!model || !model.installed)),
    downloading: model?.download.state === "downloading",
  };
}

/** Whether Generate can run. A design voice needs its description in the style box. */
export function canGenerate(voice: VoiceEntry | null, text: string, style: string, note: ModelNote): boolean {
  if (!voice || !text.trim() || note.needsDownload) return false;
  if (voice.kind === "design" && !style.trim()) return false;
  return true;
}

/** What the screen draws for the model that runs: tag chips, the language select, Expression and Guidance. */
export interface VoiceControls {
  tags: string[];
  /** Turbo's style tokens; shown with a note that their authors do not document them. */
  styleTags: string[];
  languages: string[];
  expression: VoiceSliderRange | null;
  guidance: VoiceSliderRange | null;
}

const NO_CONTROLS: VoiceControls = { tags: [], styleTags: [], languages: [], expression: null, guidance: null };

export function voiceControls(model: VoiceModelRow | null): VoiceControls {
  if (!model) return NO_CONTROLS;
  const c = model.controls ?? {};
  return {
    tags: model.capabilities.tags ? (c.tags ?? []) : [],
    styleTags: model.capabilities.tags ? (c.styleTags ?? []) : [],
    languages: model.capabilities.languageSelect ? (c.languages ?? []) : [],
    expression: model.capabilities.expression ? (c.expression ?? null) : null,
    guidance: model.capabilities.expression ? (c.guidance ?? null) : null,
  };
}

/** The language select starts on the UI language when the model speaks it, else English, else the first. */
export function defaultLanguage(languages: string[], uiLanguage: string): string {
  const base = baseLanguage(uiLanguage);
  if (languages.includes(base)) return base;
  if (languages.includes("en")) return "en";
  return languages[0] ?? "auto";
}

/** Insert ``[tag]`` at the cursor with a space on either side as needed; returns the text and the new cursor. */
export function insertTag(text: string, start: number, end: number, tag: string): { text: string; cursor: number } {
  const before = text.slice(0, Math.max(0, start));
  const after = text.slice(Math.max(start, end));
  const left = before === "" || /\s$/.test(before) ? "" : " ";
  const right = after === "" || /^\s/.test(after) ? "" : " ";
  const piece = `${left}[${tag}]${right}`;
  return { text: before + piece + after, cursor: before.length + piece.length };
}

/** A cloned voice's sample is shorter than the model asks for (Chatterbox-Turbo wants 5 s). */
export function sampleTooShort(voice: VoiceEntry | null, model: VoiceModelRow | null): boolean {
  if (!voice || voice.kind !== "clone" || !model?.minReferenceS || voice.durationS == null) return false;
  return voice.durationS < model.minReferenceS;
}

/** Whether a request-sized piece of text is too long for one cloned-voice request. */
export function cloneTextTooLong(text: string): boolean {
  return text.length > MAX_REQUEST_CHARS;
}

/** The text of a cloned-voice request: one request, so a [pause] marker becomes a paragraph break. */
export function cloneRequestText(text: string): string {
  return text.replace(/\s*\[pause\]\s*/gi, "\n\n").trim();
}

/** The Voices tab's kind filter; ``recommended`` uses the Speak picker's Recommended group. */
export function matchesFilter(voice: VoiceEntry, filter: VoiceFilter, recommended: string[] = []): boolean {
  switch (filter) {
    case "all":
      return true;
    case "recommended":
      return recommended.includes(voice.id);
    case "quick":
      return voice.kind === "builtin";
    case "natural":
      return voice.kind === "preset";
    case "cloned":
      return voice.kind === "clone";
    case "designed":
      return voice.kind === "design";
  }
}

/** The voices listed on the Voices tab: every voice except quick ones that cannot run here (an add-on card offers those). */
export function managerVoices(voices: VoiceEntry[]): VoiceEntry[] {
  return voices.filter((v) => v.kind !== "builtin" || v.available);
}

/**
 * Whether a voice can be picked for Chat read-aloud (``read``) or voice calls (``call``), D-72: it runs here now and
 * the backend's ``chatUse`` allows it (quick and natural voices both; cloned voices read-aloud only; "Describe a
 * voice" neither). An older backend without ``chatUse`` allows quick voices only.
 */
export function usableInChat(voice: VoiceEntry, use: "read" | "call" = "read"): boolean {
  if (!voice.available) return false;
  return voice.chatUse ? voice.chatUse[use] : voice.kind === "builtin";
}

/**
 * The places a voice can be the main one (D-73 S2): Speak, Chat read-aloud and voice calls, plus the fallback voice
 * that reads when the chosen chat or call voice cannot (D-75).
 */
export type VoiceUse = "speak" | "read" | "call" | "fallback";

/** The settings key each use writes; the keys stay the same so Chat, calls, the bridge and the CLI keep working. */
export const VOICE_USE_SETTING: Record<VoiceUse, "speakVoice" | "ttsVoice" | "callVoice" | "fallbackVoice"> = {
  speak: "speakVoice",
  read: "ttsVoice",
  call: "callVoice",
  fallback: "fallbackVoice",
};

/** The fallback voice by default, Kokoro's Heart; it counts only while Kokoro is installed (D-75). */
export const DEFAULT_FALLBACK_VOICE = "af_heart";

/** The ``fallbackVoice`` setting; missing (an older settings file) means Kokoro's Heart. */
export function fallbackSetting(settings: { fallbackVoice?: string }): string {
  return settings.fallbackVoice ?? DEFAULT_FALLBACK_VOICE;
}

/**
 * The fallback voice in effect for ``use``, or null when none is set or the set one cannot speak there (not
 * installed, or a cloned voice for calls). Mirrors ``voice_chat.fallback_for`` on the backend.
 */
export function effectiveFallback(voices: VoiceEntry[], settings: { fallbackVoice?: string }, use: "read" | "call" = "read"): VoiceEntry | null {
  const id = fallbackSetting(settings);
  if (!id) return null;
  const voice = voices.find((v) => v.id === id);
  return voice && usableInChat(voice, use) ? voice : null;
}

/**
 * Why a voice cannot be the main voice for ``use`` (W6's rules, D-72), or null when it can. Speak takes any voice;
 * Chat read-aloud any that runs here except "Describe a voice"; calls the same minus cloned voices.
 */
export function useBlockReason(voice: VoiceEntry, use: VoiceUse): "design" | "clone" | "unavailable" | "notAllowed" | null {
  if (use === "speak") return null;
  // The fallback follows the read-aloud rules; a cloned fallback is simply not used for calls.
  if (usableInChat(voice, use === "fallback" ? "read" : use)) return null;
  if (voice.kind === "design") return "design";
  if (use === "call" && voice.kind === "clone") return "clone";
  if (!voice.available) return "unavailable";
  return "notAllowed";
}

/** Voices that may be chosen for ``use`` in the picker drawer (Change on a main-voice slot). */
export function voicesForUse(voices: VoiceEntry[], use: VoiceUse): VoiceEntry[] {
  return use === "speak" ? voices : voices.filter((v) => useBlockReason(v, use) === null);
}

/** Which uses a voice is the main voice for, given the settings and the Speak voice in use. */
export function usesOf(
  voiceId: string,
  settings: { ttsVoice: string; callVoice?: string; fallbackVoice?: string },
  speakId: string,
  callId: string,
): VoiceUse[] {
  const uses: VoiceUse[] = [];
  if (voiceId === speakId) uses.push("speak");
  if (voiceId === settings.ttsVoice) uses.push("read");
  if (voiceId === callId) uses.push("call");
  if (voiceId === fallbackSetting(settings)) uses.push("fallback");
  return uses;
}

/**
 * A display name for a chat or call voice id without the full voice list (Chat only has the quick voices from the
 * runtime): the quick voice's name, the preset speaker ("qwen3:Ryan" is "Ryan", "orpheus:tara" is "Tara"),
 * "Turbo", "Chatterbox", or "Cloned voice".
 */
export function chatVoiceName(id: string, quick: { id: string; name: string }[] = [], cloneLabel = i18next.t("studio:voice.voices.kindClone", { defaultValue: "Cloned voice" })): string {
  const known = quick.find((v) => v.id === id);
  if (known) return known.name;
  if (id.startsWith("clone:")) return cloneLabel;
  if (id === "chatterbox-turbo") return "Turbo";
  if (id === "chatterbox") return "Chatterbox";
  const speaker = id.includes(":") ? id.slice(id.indexOf(":") + 1) : id;
  const spaced = speaker.replace(/_/g, " ");
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

/** Voices shown in the picker: built-in ones that cannot be used here are left out, as before. */
export function pickerVoices(voices: VoiceEntry[]): VoiceEntry[] {
  return voices.filter((v) => v.kind !== "builtin" || v.available);
}

const GRADE_ORDER = ["A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D+", "D", "D-", "F+", "F"];

/** Lower is better; an ungraded voice sorts after every graded one. */
export function gradeRank(grade: string | null | undefined): number {
  const index = grade ? GRADE_ORDER.indexOf(grade) : -1;
  return index < 0 ? GRADE_ORDER.length : index;
}

/** "en" from "en-US", "zh" from "zh-CN". */
function baseLanguage(code: string): string {
  return code.toLowerCase().split("-")[0] ?? "";
}

function sameLanguage(voice: VoiceEntry, uiLanguage: string): boolean {
  return baseLanguage(voice.language) === baseLanguage(uiLanguage);
}

/** The best natural voice that runs now: a preset in the UI language, else the first preset that runs. */
export function bestNaturalVoice(voices: VoiceEntry[], uiLanguage: string): VoiceEntry | null {
  const ready = voices.filter((v) => v.kind === "preset" && v.available);
  return ready.find((v) => sameLanguage(v, uiLanguage)) ?? ready[0] ?? null;
}

/** The top-graded quick (Kokoro) voice for the UI language; the list order breaks ties. */
export function topQuickVoice(voices: VoiceEntry[], uiLanguage: string): VoiceEntry | null {
  const quick = voices.filter((v) => v.kind === "builtin" && v.available);
  const pool = quick.filter((v) => sameLanguage(v, uiLanguage));
  const ranked = [...(pool.length > 0 ? pool : quick)].map((v, i) => ({ v, i }));
  ranked.sort((a, b) => gradeRank(a.v.grade) - gradeRank(b.v.grade) || a.i - b.i);
  return ranked[0]?.v ?? null;
}

/**
 * Which voice Speak starts on: the voice last used in Speak (``speakVoice``, apart from the chat voice); else the
 * best installed natural voice for the UI language; else the top-graded quick voice for the UI language; else the
 * first usable voice.
 */
export function defaultVoice(voices: VoiceEntry[], speakVoice: string, uiLanguage: string): string {
  const list = pickerVoices(voices);
  return (
    list.find((v) => v.id === speakVoice && speakVoice !== "")?.id ??
    bestNaturalVoice(list, uiLanguage)?.id ??
    topQuickVoice(list, uiLanguage)?.id ??
    list[0]?.id ??
    ""
  );
}

/** Quick voices graded at least this well make the shortlist (most others sound poor). */
const SHORTLIST_FLOOR = gradeRank("C");
const SHORTLIST_PER_GENDER = 3;
const SHORTLIST_FALLBACK = 6;

/**
 * The quick voices shown before "All voices": per language, the best graded (C or better), at most three of each
 * gender, best first. A language with no graded voice (Spanish, Portuguese) or only poor ones (Mandarin) shows its
 * first six; the expander shows the rest. American English gives Heart, Bella, Nicole, Fenrir, Michael, Puck.
 */
export function quickShortlist(voices: VoiceEntry[]): VoiceEntry[] {
  const ranked = voices.map((v, i) => ({ v, i })).sort((a, b) => gradeRank(a.v.grade) - gradeRank(b.v.grade) || a.i - b.i);
  const perGender: Record<string, number> = {};
  const picked = ranked
    .filter(({ v }) => gradeRank(v.grade) <= SHORTLIST_FLOOR)
    .filter(({ v }) => {
      const key = v.gender ?? "other";
      perGender[key] = (perGender[key] ?? 0) + 1;
      return perGender[key] <= SHORTLIST_PER_GENDER;
    })
    .map(({ v }) => v);
  return picked.length > 0 ? picked : voices.slice(0, SHORTLIST_FALLBACK);
}

/**
 * The languages a voice speaks, as plain codes without a region ("en" for American and British English). A voice of a
 * model with many languages speaks all of them. Null: any, as cloned and designed voices, or not known.
 */
export function spokenLanguages(voice: VoiceEntry, models: VoiceModelRow[]): string[] | null {
  if (voice.kind === "clone" || voice.kind === "design") return null;
  const codes = voice.language === "auto" ? (chooseModel(voice, models)?.controls?.languages ?? []) : [voice.language];
  return codes.length > 0 ? [...new Set(codes.map((code) => code.split("-")[0].toLowerCase()))] : null;
}

/** The language label a quick voice is grouped under. */
export function quickLanguage(voice: VoiceEntry): string {
  return voice.languageLabel ?? voice.language;
}

export interface VoiceGroups {
  /** Best natural voice, top quick voice, newest cloned voice, design card: picked for this machine and UI language. */
  recommended: VoiceEntry[];
  /** Kokoro voices that run here, plus those an add-on unlocks (Mandarin), in list order. */
  quick: VoiceEntry[];
  clones: VoiceEntry[];
  design: VoiceEntry | null;
  /** Natural presets other than the recommended one. */
  more: VoiceEntry[];
}

/** The Speak picker's groups, in the order shown: Recommended, Quick, Cloned, Designed, More. */
export function groupVoices(voices: VoiceEntry[], uiLanguage: string, modelsAvailable: boolean): VoiceGroups {
  const quick = voices.filter((v) => v.kind === "builtin" && (v.available || Boolean(v.addon)));
  const clones = voices.filter((v) => v.kind === "clone");
  const design = voices.find((v) => v.kind === "design") ?? null;
  const presets = voices.filter((v) => v.kind === "preset");
  const natural = modelsAvailable ? bestNaturalVoice(presets, uiLanguage) : null;
  const topQuick = topQuickVoice(quick, uiLanguage);
  const recommended = [natural, topQuick, clones[0] ?? null, modelsAvailable ? design : null].filter((v): v is VoiceEntry => Boolean(v));
  return { recommended, quick, clones, design, more: presets.filter((v) => v.id !== natural?.id) };
}

/** The model the "Install a better voice" card offers: the style-capable CustomVoice model. */
export function recommendedNaturalModel(models: VoiceModelRow[]): VoiceModelRow | null {
  const custom = models.filter((m) => m.kind === "custom" && m.supported);
  return custom.find((m) => m.capabilities.style) ?? custom[0] ?? null;
}

/** The install card shows while no natural (CustomVoice) model is downloaded on a machine that can run one. */
export function showInstallCard(models: VoiceModelRow[], modelsAvailable: boolean): boolean {
  if (!modelsAvailable) return false;
  const custom = models.filter((m) => m.kind === "custom");
  return custom.length > 0 && !custom.some((m) => m.installed);
}

/** The size a Download button fetches, in GB with one decimal: the model plus companions when the catalogue says so. */
export function downloadSizeGb(model: VoiceModelRow): number {
  return oneDecimal(model.downloadGb ?? model.sizeGb);
}

/** What ffmpeg's absence takes away: pitch on every voice, speed on every voice except the quick ones (they set speed themselves). */
export function ffmpegLimits(voice: VoiceEntry | null): { speed: boolean; pitch: boolean } {
  if (!voice?.needsFfmpeg) return { speed: true, pitch: true };
  return { speed: voice.kind === "builtin", pitch: false };
}

/** Where a voice's language comes from, for the "This voice can" line. */
export type VoiceLanguages = { kind: "select"; codes: string[] } | { kind: "own"; label: string } | { kind: "any" } | null;

export interface VoiceAbilities {
  speed: boolean;
  style: boolean;
  tags: boolean;
  languages: VoiceLanguages;
}

/**
 * What the chosen voice can do, for the one "This voice can" line under the voice row. ``style`` is whether the style
 * box (or a designed voice's description) works; ``languages`` is the model's language select when it has one, else the
 * voice's own language, "any" for a designed voice, and nothing for a cloned voice whose language is not recorded.
 */
export function voiceAbilities(voice: VoiceEntry | null, controls: VoiceControls, styleEnabled: boolean): VoiceAbilities | null {
  if (!voice) return null;
  let languages: VoiceLanguages = null;
  if (controls.languages.length > 0) languages = { kind: "select", codes: controls.languages };
  else if (voice.kind === "design") languages = { kind: "any" };
  else if (voice.language && voice.language !== "auto") languages = { kind: "own", label: voice.languageLabel ?? voice.language };
  return {
    speed: ffmpegLimits(voice).speed,
    style: styleEnabled,
    tags: controls.tags.length > 0,
    languages,
  };
}

/** The sentence that stands where an unusable style box was. */
export type StyleGapKind = "needsNatural" | "builtinNone" | "clone" | "smallModel" | "tags" | "expression";

export interface StyleGap {
  kind: StyleGapKind;
  /** The one button: download ``model``, open the voice picker, or nothing (``downloading`` shows progress text instead). */
  action: "download" | "choose" | "downloading" | null;
  model: VoiceModelRow | null;
}

/**
 * Why the style box is gone and what fixes it. A quick voice with a natural model to get: "Style needs a natural voice"
 * with that model's Download (the one the install card offers); with one already downloaded: choose a natural voice.
 * A preset on the small model: download the style-capable one. Null when the style box is usable.
 */
export function styleGap(styleInfo: StyleState, models: VoiceModelRow[], modelsAvailable: boolean): StyleGap | null {
  if (styleInfo.enabled || styleInfo.reason === "none") return null;
  switch (styleInfo.reason) {
    case "builtin": {
      const natural = modelsAvailable ? recommendedNaturalModel(models) : null;
      if (!natural) return { kind: "builtinNone", action: null, model: null };
      if (natural.installed) return { kind: "needsNatural", action: "choose", model: natural };
      return { kind: "needsNatural", action: natural.download.state === "downloading" ? "downloading" : "download", model: natural };
    }
    case "smallModel": {
      const unlock = styleInfo.unlockWith;
      if (!unlock || unlock.installed) return { kind: "smallModel", action: null, model: null };
      return { kind: "smallModel", action: unlock.download.state === "downloading" ? "downloading" : "download", model: unlock };
    }
    case "clone":
      return { kind: "clone", action: null, model: null };
    case "tags":
      return { kind: "tags", action: null, model: null };
    case "expression":
      return { kind: "expression", action: null, model: null };
  }
}

/** The session's most recent clips stay under Generate; this many, newest first. */
export const MAX_RECENT_CLIPS = 5;

/** ``item`` first, the list cut to ``max``; ``dropped`` are the ones that fell off (their object URLs can be freed). A
 * clip that is not in the Library is only here, so it stays. */
export function addRecent<T extends { libraryId: string | null }>(list: T[], item: T, max = MAX_RECENT_CLIPS): { list: T[]; dropped: T[] } {
  const all = [item, ...list];
  const stays = (clip: T, i: number) => i < max || !clip.libraryId;
  return { list: all.filter(stays), dropped: all.filter((clip, i) => !stays(clip, i)) };
}

/** What the one button on a voice error does on Speak. */
export type ErrorTarget = "retry" | "models" | "settings" | "download" | "picker" | "clone";

/**
 * The place a coded voice error's action leads on Speak: the voice setup (Models) for installs and model choices, the
 * model's own download when one is chosen and missing, Settings for ffmpeg and a Hugging Face token, the voice picker
 * for another voice or language, the clone form for a sample or permission. Null for "none" (the sentence stands alone).
 */
export function errorTarget(action: VoiceErrorAction): ErrorTarget | null {
  switch (action) {
    case "install-voice-runtime":
    case "install-addon":
    case "smaller-model":
    case "pick-another-model":
      return "models";
    case "download-model":
      return "download";
    case "install-ffmpeg":
    case "add-hf-token":
      return "settings";
    case "pick-another-language":
      return "picker";
    case "change-sample":
    case "confirm-permission":
      return "clone";
    case "retry":
      return "retry";
    default:
      return null;
  }
}
