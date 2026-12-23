/**
 * The catalogue's music and effects models for a film's pickers (the Models card on Overview, the New project dialog):
 * read once a session, split by kind, the installed ones offered.
 */
import { useEffect, useState } from "react";
import { getMusicCatalog } from "../../../../api";
import type { MusicModelVariant } from "../../../../types";
import type { ModelChoice } from "../../ProjectDefaultsPanel";

export interface AudioModels {
  music: MusicModelVariant[];
  sound: MusicModelVariant[];
}

/** The catalogue's music and sound rows, once per session. */
let cachedAudio: AudioModels | null = null;

export function audioModelsOf(families: { kind?: "music" | "sound"; variants: MusicModelVariant[] }[]): AudioModels {
  const out: AudioModels = { music: [], sound: [] };
  for (const family of families) {
    for (const variant of family.variants) {
      out[(variant.kind ?? family.kind ?? "music") === "sound" ? "sound" : "music"].push(variant);
    }
  }
  return out;
}

export function isReady(variant: MusicModelVariant): boolean {
  return variant.ready ?? Boolean(variant.availableLocally);
}

/** The rows, or null while they are not known: until the first read, and after one that failed, which is tried again. */
export function useAudioModels(enabled = true): AudioModels | null {
  const [models, setModels] = useState<AudioModels | null>(cachedAudio);
  useEffect(() => {
    if (cachedAudio || !enabled) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const read = (wait: number) => {
      getMusicCatalog()
        .then((catalog) => {
          cachedAudio = audioModelsOf(catalog.families);
          if (live) setModels(cachedAudio);
        })
        .catch(() => {
          if (live) timer = setTimeout(() => read(Math.min(wait * 2, 30_000)), wait);
        });
    };
    read(2_000);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [enabled]);
  return models;
}

/** The installed rows as choices, with the saved one kept in the list (and marked) when it is not installed. */
export function audioChoices(rows: MusicModelVariant[], saved: string | null | undefined, notInstalled: (name: string) => string): ModelChoice[] {
  const choices = rows.filter(isReady).map((row) => ({ id: row.id, name: row.name }));
  const current = saved && saved !== "none" ? rows.find((row) => row.id === saved) : undefined;
  if (current && !isReady(current)) choices.unshift({ id: current.id, name: notInstalled(current.name) });
  return choices;
}
