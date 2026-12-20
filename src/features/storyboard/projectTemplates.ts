/**
 * Start-from choices for a new project (D-65): client-side data only, the kind of project and its format. No choice
 * writes shots (polish review M6, B1533 m12): the shot list (Trailer, Dialogue scene, Music video or free) is picked
 * on Overview's "Shot list" row, the one place shot templates live. Blank is the default. "Music video" (audit change 9) adds no shots: the project opens
 * on the Song stage and its shots come from cutting the song. "Edit my own files" (D0224) adds no shots either: it
 * opens on the Editor, where the user brings in their own videos, pictures and music. "Sample film" (S12) is different: it copies the
 * bundled, finished four-shot film (its shots here only give the count and titles shown in the dialog).
 */
import type { StoryboardExportPreset, StoryboardResolution } from "../../types";

export interface TemplateShot {
  /** i18n key under `templates.shots.` and its English text. */
  key: string;
  title: string;
  stillPrompt: string;
  seconds: number;
}

export interface ProjectTemplate {
  id: "blank" | "editor" | "musicVideo" | "sample";
  label: string;
  aspect: StoryboardExportPreset;
  resolution: StoryboardResolution;
  fps: number;
  /** The sample film's shots, for the count and titles in the dialog; empty for every other choice. */
  shots: TemplateShot[];
  /** Copies the bundled sample film instead of making an empty project from the format and shots. */
  sample?: boolean;
  /** Audit change 9: the project opens on the Song stage of the stage rail; its shots come from cutting the song. */
  musicVideo?: boolean;
  /** D0224: "Edit my own files": the project opens on the Editor tab and shows only the Editor, Mixer and Export. */
  editor?: boolean;
}

/** D0267: the sample film is hidden until there is a top-notch one to show; its files stay for the tests. */
export const SHOW_SAMPLE_PROJECT = false;

export const PROJECT_TEMPLATES: ProjectTemplate[] = [
  { id: "blank", label: "Blank", aspect: "16:9", resolution: "720p", fps: 24, shots: [] },
  { id: "musicVideo", label: "Music video", aspect: "16:9", resolution: "720p", fps: 24, shots: [], musicVideo: true },
  { id: "editor", label: "Edit my own files", aspect: "16:9", resolution: "1080p", fps: 30, shots: [], editor: true },
  {
    id: "sample",
    label: "Sample film",
    aspect: "16:9",
    resolution: "480p",
    fps: 24,
    sample: true,
    shots: [
      { key: "sampleDawn", title: "Dawn on the cliff", stillPrompt: "", seconds: 2 },
      { key: "sampleLamp", title: "The lamp", stillPrompt: "", seconds: 2 },
      { key: "sampleSea", title: "Out at sea", stillPrompt: "", seconds: 2 },
      { key: "sampleNight", title: "Night watch", stillPrompt: "", seconds: 2 },
    ],
  },
];

export function templateById(id: string): ProjectTemplate {
  return PROJECT_TEMPLATES.find((template) => template.id === id) ?? PROJECT_TEMPLATES[0];
}

/** The choices the New project dialog offers. */
export const OFFERED_TEMPLATES = PROJECT_TEMPLATES.filter((template) => SHOW_SAMPLE_PROJECT || !template.sample);
