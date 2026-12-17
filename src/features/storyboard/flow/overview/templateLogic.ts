/** The Overview's "Shot list" row (B1492): its chips and the line that says what the template in force gives. */
import type { StoryboardShotTemplates } from "../../../../api/storyboardPlan";
import type { StoryboardShotTemplateChoice } from "../../../../types";

const NAMES: Record<string, { key: string; label: string }> = {
  trailer: { key: "trailer", label: "Trailer" },
  dialogue: { key: "dialogue", label: "Dialogue scene" },
  "music-video": { key: "musicVideo", label: "Music video" },
};

export interface TemplateChoice {
  id: StoryboardShotTemplateChoice;
  /** i18n key under `flow.overview.template`, and its English. */
  key: string;
  label: string;
  /** Automatic's suggestion, named inside its label ("Automatic: Trailer"). */
  name?: string;
  nameLabel?: string;
}

/** Automatic (naming what it picks when it picks one), None, then each template. */
export function templateChoices(suggested: string | null): TemplateChoice[] {
  const named = suggested ? NAMES[suggested] : undefined;
  const auto: TemplateChoice = named
    ? { id: "auto", key: "autoNamed", label: "Automatic: {name}", name: named.key, nameLabel: named.label }
    : { id: "auto", key: "auto", label: "Automatic" };
  return [
    auto,
    { id: "none", key: "none", label: "None, free" },
    ...(["trailer", "dialogue", "music-video"] as const).map((id) => ({ id, key: NAMES[id].key, label: NAMES[id].label })),
  ];
}

export interface TemplateSummary {
  kind: "free" | "trailer" | "dialogue" | "musicVideo" | "musicVideoSong";
  label: string;
  count: number;
  /** The template's parts in film order, each once in a row ("verse, chorus, verse"). */
  beats: string[];
}

const SUMMARY: Record<string, string> = {
  trailer: "{count} shots: {parts}.",
  dialogue: "{count} shots: {parts}.",
  musicVideo: "{count} shots in the shape of a song: {parts}. With a song attached, the cuts follow its parts and beats.",
  musicVideoSong: "{count} shots cut to the song's parts and beats: {parts}.",
};

export function templateSummary(info: StoryboardShotTemplates): TemplateSummary {
  if (!NAMES[info.used] || info.slots.length === 0) return { kind: "free", label: "", count: 0, beats: [] };
  const kind = info.used === "music-video" ? (info.song ? "musicVideoSong" : "musicVideo") : (NAMES[info.used].key as "trailer" | "dialogue");
  const beats = info.slots.map((slot) => slot.beat).filter((beat, i, all) => i === 0 || all[i - 1] !== beat);
  return { kind, label: SUMMARY[kind], count: info.slots.length, beats };
}

const BEATS: Record<string, string> = {
  hook: "hook", world: "the world", trouble: "trouble", montage: "montage", sting: "last surprise",
  place: "the place", open: "first lines", detail: "a detail", exchange: "back and forth", turn: "the turn",
  key: "key lines", release: "release", intro: "intro", verse: "verse", chorus: "chorus", bridge: "bridge",
  outro: "outro",
};

/** The parts as one comma list, each translated by `name(beat, english)`. */
export function beatsText(beats: string[], name: (beat: string, english: string) => string): string {
  return beats.map((beat) => name(beat, BEATS[beat] ?? beat)).join(", ");
}
