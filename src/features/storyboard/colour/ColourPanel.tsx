/**
 * The Colour group on the Export step (B1490): how strongly each shot is matched to its scene's first shot, one light
 * look over every shot, grain on the whole film, and one shot before and after, with its reference to change or turn
 * off. A closed group under the export settings like the brand cards; the frames load only while it is open.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchStoryboardColourFrame, getStoryboardColour } from "../../../api";
import { Disclosure } from "../../../components/Disclosure";
import { summaryLine } from "../../../components/studioSummary";
import type { StoryboardColourOverview, StoryboardColourSettings, StoryboardProject } from "../../../types";
import type { SaveResult } from "../unsavedText";
import {
  COLOUR_DEFAULTS,
  COLOUR_GRAINS,
  COLOUR_LOOKS,
  COLOUR_MATCHES,
  colourChanged,
  colourOf,
  colourPatch,
  shotChoice,
  shotChoicePatch,
  shotName,
} from "./colourLogic";
import "./colour.css";

export interface ColourPanelProps {
  project: StoryboardProject;
  disabled: boolean;
  /** Sends an `edit_project` patch. */
  onChange: (patch: ReturnType<typeof colourPatch>) => SaveResult | Promise<unknown> | void;
}

interface Frames {
  key: string;
  before: string | null;
  after: string | null;
  error: string | null;
}

function useOverview(projectId: string, revision: number, open: boolean): StoryboardColourOverview | null {
  const [overview, setOverview] = useState<StoryboardColourOverview | null>(null);
  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    getStoryboardColour(projectId)
      .then((next) => !cancelled && setOverview(next))
      .catch(() => !cancelled && setOverview(null));
    return () => {
      cancelled = true;
    };
  }, [projectId, revision, open]);
  return overview;
}

function useFrames(projectId: string, shotId: string | null, revision: number): Frames | null {
  const [frames, setFrames] = useState<Frames | null>(null);
  useEffect(() => {
    if (!shotId) return;
    let cancelled = false;
    const urls: string[] = [];
    const key = `${shotId}:${revision}`;
    setFrames((old) => (old && old.key.startsWith(`${shotId}:`) ? old : { key, before: null, after: null, error: null }));
    Promise.all([
      fetchStoryboardColourFrame(projectId, shotId, "before"),
      fetchStoryboardColourFrame(projectId, shotId, "after"),
    ])
      .then(([before, after]) => {
        urls.push(before, after);
        if (!cancelled) setFrames({ key, before, after, error: null });
      })
      .catch((err: unknown) => {
        if (!cancelled) setFrames({ key, before: null, after: null, error: err instanceof Error ? err.message : String(err) });
      });
    return () => {
      cancelled = true;
      urls.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [projectId, shotId, revision]);
  return frames;
}

export function ColourPanel({ project, disabled, onChange }: ColourPanelProps) {
  const { t } = useTranslation("studio");
  const settings = colourOf(project);
  const [open, setOpen] = useState(false);
  const overview = useOverview(project.id, project.revision, open);
  const filmShots = overview?.shots ?? [];
  const [picked, setPicked] = useState<string | null>(null);
  const shotId = picked && filmShots.some((s) => s.id === picked) ? picked : (filmShots.find((s) => s.reference)?.id ?? filmShots[0]?.id ?? null);
  const frames = useFrames(project.id, open ? shotId : null, project.revision);
  const row = filmShots.find((s) => s.id === shotId) ?? null;
  const name = (id: string) => shotName(project, id, (n) => t("colourFinish.shotN", { defaultValue: "Shot {n}", n }));

  const matchNames: Record<StoryboardColourSettings["match"], string> = {
    off: t("colourFinish.match.off", { defaultValue: "Off" }),
    light: t("colourFinish.match.light", { defaultValue: "Light" }),
    medium: t("colourFinish.match.medium", { defaultValue: "Medium" }),
    strong: t("colourFinish.match.strong", { defaultValue: "Strong" }),
  };
  const lookNames: Record<StoryboardColourSettings["look"], string> = {
    none: t("colourFinish.look.none", { defaultValue: "None" }),
    warm: t("colourFinish.look.warm", { defaultValue: "Warm" }),
    cool: t("colourFinish.look.cool", { defaultValue: "Cool" }),
    film: t("colourFinish.look.film", { defaultValue: "Soft film" }),
    vivid: t("colourFinish.look.vivid", { defaultValue: "Vivid" }),
  };
  const grainNames: Record<StoryboardColourSettings["grain"], string> = {
    off: t("colourFinish.grain.off", { defaultValue: "Off" }),
    fine: t("colourFinish.grain.fine", { defaultValue: "Fine" }),
    medium: t("colourFinish.grain.medium", { defaultValue: "More" }),
  };
  const summary = summaryLine([
    settings.match === "off"
      ? t("colourFinish.summaryNoMatch", { defaultValue: "No matching" })
      : t("colourFinish.summaryMatch", { defaultValue: "Match: {strength}", strength: matchNames[settings.match] }),
    settings.look !== "none" ? t("colourFinish.summaryLook", { defaultValue: "Look: {look}", look: lookNames[settings.look] }) : null,
    settings.grain !== "off" ? t("colourFinish.summaryGrain", { defaultValue: "Grain: {grain}", grain: grainNames[settings.grain] }) : null,
  ]);

  function pills<K extends "match" | "look" | "grain">(key: K, ids: StoryboardColourSettings[K][], names: Record<string, string>, label: string) {
    return (
      <>
        <span className="eyebrow">{label}</span>
        <div className="preset-row" role="radiogroup" aria-label={label}>
          {ids.map((id) => (
            <button
              key={id}
              type="button"
              role="radio"
              aria-checked={settings[key] === id}
              className={`preset-pill${settings[key] === id ? " active" : ""}`}
              disabled={disabled}
              onClick={() => settings[key] !== id && void onChange(colourPatch({ [key]: id } as Partial<StoryboardColourSettings>))}
            >
              {names[id]}
            </button>
          ))}
        </div>
      </>
    );
  }

  const choice = shotId ? shotChoice(settings, shotId) : "auto";
  const sceneFirst = row ? filmShots.find((s) => s.scene === row.scene && s.sceneFirst)?.id ?? null : null;

  return (
    <Disclosure
      id="export-colour"
      title={t("colourFinish.title", { defaultValue: "Colour" })}
      summary={summary}
      changed={colourChanged(settings)}
      onReset={() => void onChange(colourPatch({ ...COLOUR_DEFAULTS }))}
      open={open}
      onToggle={setOpen}
    >
      <section className="colour-finish" aria-label={t("colourFinish.title", { defaultValue: "Colour" })}>
        <div className="colour-finish__options">
          {pills("match", COLOUR_MATCHES, matchNames, t("colourFinish.matchLabel", { defaultValue: "Match each shot to its scene" }))}
          {pills("look", COLOUR_LOOKS, lookNames, t("colourFinish.lookLabel", { defaultValue: "Look" }))}
          {pills("grain", COLOUR_GRAINS, grainNames, t("colourFinish.grainLabel", { defaultValue: "Grain" }))}
          <p className="muted-text export-panel__hint">
            {t("colourFinish.hint", {
              defaultValue: "Shots move toward the colour of their scene's first shot, never far. Your clips are not changed; turn it off any time.",
            })}
          </p>
        </div>
        {filmShots.length > 0 && shotId ? (
          <div className="colour-finish__shot">
            <div className="colour-finish__pickers">
            <label className="colour-finish__field">
              <span className="eyebrow">{t("colourFinish.shotLabel", { defaultValue: "Shot" })}</span>
              <select className="text-input" value={shotId} onChange={(event) => setPicked(event.target.value)}>
                {filmShots.map((s) => (
                  <option key={s.id} value={s.id}>
                    {t("colourFinish.shotOption", { defaultValue: "{shot} (scene {scene})", shot: name(s.id), scene: s.scene })}
                  </option>
                ))}
              </select>
            </label>
            {settings.match !== "off" ? (
              <label className="colour-finish__field">
                <span className="eyebrow">{t("colourFinish.matchTo", { defaultValue: "Match to" })}</span>
                <select
                  className="text-input"
                  value={choice}
                  disabled={disabled}
                  onChange={(event) => void onChange(shotChoicePatch(settings, shotId, event.target.value))}
                >
                  <option value="auto">
                    {sceneFirst && sceneFirst !== shotId
                      ? t("colourFinish.auto", { defaultValue: "First shot of the scene ({shot})", shot: name(sceneFirst) })
                      : t("colourFinish.autoSelf", { defaultValue: "First shot of the scene (this one)" })}
                  </option>
                  {filmShots.filter((s) => s.id !== shotId).map((s) => (
                    <option key={s.id} value={s.id}>{name(s.id)}</option>
                  ))}
                  <option value="off">{t("colourFinish.dontMatch", { defaultValue: "Do not match this shot" })}</option>
                </select>
              </label>
            ) : null}
            </div>
            <div className="colour-finish__compare" aria-live="polite">
              {(["before", "after"] as const).map((which) => (
                <figure key={which} className="colour-finish__frame">
                  {frames?.[which] ? (
                    <img src={frames[which] ?? undefined} alt={which === "before"
                      ? t("colourFinish.beforeAlt", { defaultValue: "The shot as made" })
                      : t("colourFinish.afterAlt", { defaultValue: "The shot as it will be exported" })} />
                  ) : (
                    <div className="colour-finish__placeholder" aria-hidden="true" />
                  )}
                  <figcaption className="muted-text">
                    {which === "before"
                      ? t("colourFinish.before", { defaultValue: "Before" })
                      : t("colourFinish.after", { defaultValue: "After" })}
                  </figcaption>
                </figure>
              ))}
            </div>
            {frames?.error ? <p className="error-text" role="alert">{frames.error}</p> : null}
            {row && !row.reference && settings.match !== "off" ? (
              <p className="muted-text export-panel__hint">
                {row.off
                  ? t("colourFinish.notMatched", { defaultValue: "This shot is not matched; the look and grain still apply." })
                  : t("colourFinish.isReference", { defaultValue: "This shot sets the colour for its scene." })}
              </p>
            ) : null}
          </div>
        ) : open && overview && filmShots.length === 0 ? (
          <p className="muted-text">{t("colourFinish.noShots", { defaultValue: "Shots appear here once they have a clip." })}</p>
        ) : null}
      </section>
    </Disclosure>
  );
}
