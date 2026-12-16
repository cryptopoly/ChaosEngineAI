/**
 * The Timeline step's sound layers (B1491): one volume per layer (speech on top, the clips' own sound, the ambience
 * of each scene, the music), whether each clip's own sound is levelled before the film is joined, how far music and
 * ambience dip while a line is spoken, and the ambience beds (one per scene, made with the sound model or cut from
 * the scene's own clip sound). It lists the shots whose clip had music in its sound, muted, with "Keep its sound".
 * Everything is set at the mix: the clips and sounds themselves are never changed.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { PlayIcon } from "../../../components/icons/ActionIcons";
import type { StoryboardProject, StoryboardSoundSettings } from "../../../types";
import { failureOf } from "../usePlan";
import type { UseStoryboardResult } from "../useStoryboard";
import { cancelAmbienceJob, getAmbience, getAmbienceJob, makeAmbience, type AmbienceJob, type AmbienceState } from "./soundApi";
import { DUCK_CHOICES, LAYERS, LAYER_MAX_DB, LAYER_MIN_DB, clampLayer, dbText, soundSettings, type LayerKey } from "./soundLogic";
import "./sound.css";

const POLL_MS = 1000;
const going = (job: AmbienceJob | null) => job?.state === "queued" || job?.state === "running";

export interface SoundLayersCardProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  disabled: boolean;
}

const SETTLE_MS = 600; // a slider saves once it stops moving, so dragging or holding a key is one change

function LayerSlider({ id, label, value, disabled, onCommit }: {
  id: string; label: string; value: number; disabled: boolean; onCommit: (db: number) => void;
}) {
  const [draft, setDraft] = useState(value);
  const timer = useRef<number | null>(null);
  useEffect(() => setDraft(value), [value]);
  useEffect(() => () => {
    if (timer.current !== null) window.clearTimeout(timer.current);
  }, []);
  const save = (db: number) => {
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = null;
    if (db !== value) onCommit(clampLayer(db));
  };
  return (
    <label className="sound-layers__row" htmlFor={id}>
      <span>{label}</span>
      <input id={id} type="range" min={LAYER_MIN_DB} max={LAYER_MAX_DB} step={1} value={draft} disabled={disabled}
        onChange={(event) => {
          const db = Number(event.target.value);
          setDraft(db);
          if (timer.current !== null) window.clearTimeout(timer.current);
          timer.current = window.setTimeout(() => save(db), SETTLE_MS);
        }}
        onBlur={() => save(draft)} />
      <output htmlFor={id} className="sound-layers__db">{dbText(draft)}</output>
    </label>
  );
}

export function SoundLayersCard({ story, project, disabled }: SoundLayersCardProps) {
  const { t } = useTranslation("studio");
  const sound = soundSettings(project);
  const [state, setState] = useState<AmbienceState | null>(null);
  const [job, setJob] = useState<AmbienceJob | null>(null);
  const [error, setError] = useState<string | null>(null);

  const read = useCallback(async () => {
    try {
      const next = await getAmbience(project.id);
      setState(next);
      if (going(next.job)) setJob(next.job);
    } catch {
      setState(null);
    }
  }, [project.id]);

  useEffect(() => {
    void read();
  }, [read, project.revision]);

  const finish = useCallback(async (done: AmbienceJob) => {
    setJob(done);
    if (done.state === "failed") setError(done.error ?? t("flow.sound.failed", { defaultValue: "The ambience could not be made." }));
    await story.reload();
  }, [story, t]);

  useEffect(() => {
    if (!job || !going(job)) return;
    const timer = window.setInterval(() => {
      getAmbienceJob(project.id, job.id)
        .then((next) => (going(next) ? setJob(next) : void finish(next)))
        .catch(() => undefined);
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [job, project.id, finish]);

  const set = (change: Partial<StoryboardSoundSettings>) => void story.op("edit_project", { export: { sound: change } });

  async function start() {
    setError(null);
    try {
      setJob(await makeAmbience(project.id));
    } catch (err) {
      setError(failureOf(err).message);
    }
  }

  const labels: Record<LayerKey, string> = {
    dialogueDb: t("flow.sound.layer.dialogue", { defaultValue: "Speech" }),
    clipDb: t("flow.sound.layer.clip", { defaultValue: "Clip sound" }),
    ambienceDb: t("flow.sound.layer.ambience", { defaultValue: "Ambience" }),
    musicDb: t("flow.sound.layer.music", { defaultValue: "Music" }),
  };
  const busy = going(job);
  const scenes = state?.scenes.length ?? 0;
  const withBed = state ? state.scenes.filter((s) => s.bed).length : 0;
  const music = state?.music ?? [];

  return (
    <section className="flow-timeline__card" aria-labelledby="flow-sound-title" data-testid="sound-layers-card">
      <h3 id="flow-sound-title">{t("flow.sound.title", { defaultValue: "Sound layers" })}</h3>
      <p className="muted-text">
        {t("flow.sound.body", { defaultValue: "Speech on top, then the clips' own sound, the ambience of each scene and the music. Changes here never alter the sounds themselves." })}
      </p>
      <div className="sound-layers__rows">
        {LAYERS.map((key) => (
          <LayerSlider key={key} id={`sound-layer-${key}`} label={labels[key]} value={sound[key]} disabled={disabled}
            onCommit={(db) => set({ [key]: db })} />
        ))}
      </div>
      <label className="check-row">
        <input type="checkbox" checked={sound.levelClips} disabled={disabled} onChange={(event) => set({ levelClips: event.target.checked })} />
        {t("flow.sound.level", { defaultValue: "Even out each clip's own sound" })}
      </label>
      <label className="flow-timeline__field">
        <span className="eyebrow">{t("flow.sound.duck", { defaultValue: "Music and ambience under speech" })}</span>
        <select className="text-input" value={sound.duckDb} disabled={disabled} onChange={(event) => set({ duckDb: Number(event.target.value) })}>
          {DUCK_CHOICES.map((db) => (
            <option key={db} value={db}>
              {db === 0
                ? t("flow.sound.duckOff", { defaultValue: "No dip" })
                : t("flow.sound.duckBy", { defaultValue: "{db} dB quieter", db })}
            </option>
          ))}
        </select>
      </label>
      <label className="check-row">
        <input type="checkbox" checked={sound.ambience} disabled={disabled} onChange={(event) => set({ ambience: event.target.checked })} />
        {t("flow.sound.ambience", { defaultValue: "One ambience bed under each scene" })}
      </label>
      {sound.ambience && state ? (
        <p className="muted-text" role="status" data-testid="ambience-status">
          {busy && job
            ? t("flow.sound.making", { defaultValue: "Making ambience {done} of {total}…", done: Math.min(job.made.length + 1, Math.max(job.total, 1)), total: Math.max(job.total, 1) })
            : t("flow.sound.scenes", { defaultValue: "{withBed} of {scenes, plural, one {# scene} other {# scenes}} have ambience.", withBed, scenes })}
          {" "}
          {state.how === "model" && state.model
            ? t("flow.sound.fromModel", { defaultValue: "Made with {model} from the place's words.", model: state.model.name ?? state.model.id })
            : state.how === "clips"
              ? t("flow.sound.fromClips", { defaultValue: "No sound model here: each bed is cut from the scene's own clip sound." })
              : null}
        </p>
      ) : null}
      {sound.ambience && state?.left && !state.how && state.reason ? <p className="callout warn">{state.reason}</p> : null}
      {error ? <p className="callout error" role="alert">{error}</p> : null}
      {job?.state === "done" && job.notes.length ? <p className="callout">{job.notes.join(" ")}</p> : null}
      {sound.ambience ? (
        <div className="flow-timeline__actions">
          {busy && job ? (
            <button type="button" className="secondary-button" onClick={() => void cancelAmbienceJob(project.id, job.id)}>
              {t("flow.sound.stop", { defaultValue: "Stop" })}
            </button>
          ) : (
            <button type="button" className="secondary-button" disabled={disabled || !state || (!state.left && !state.unmeasured) || (!state.how && state.left > 0)}
              onClick={() => void start()}>
              <PlayIcon aria-hidden="true" />
              {t("flow.sound.make", { defaultValue: "Make the ambience" })}
            </button>
          )}
        </div>
      ) : null}
      {music.length ? (
        <div className="callout" data-testid="clip-music-list">
          <p>{t("flow.sound.musicFound", { defaultValue: "{n, plural, one {Music was found in the sound of shot {shots}. Its sound is muted in the film.} other {Music was found in the sound of shots {shots}. Their sound is muted in the film.}}", n: music.length, shots: music.map((m) => m.number ?? "?").join(", ") })}</p>
          <div className="flow-timeline__actions">
            {music.map((m) => (
              <button key={m.shotId} type="button" className="secondary-button" disabled={disabled}
                onClick={() => void story.op("edit_shot", { shotId: m.shotId, keepClipMusic: true })}>
                {t("flow.sound.keepShot", { defaultValue: "Keep the sound of shot {n}", n: m.number ?? "?" })}
              </button>
            ))}
          </div>
        </div>
      ) : null}
    </section>
  );
}
