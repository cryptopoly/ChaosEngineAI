/**
 * The Timeline step's Effects card: describe a sound and make it at the playhead with the project's effects model
 * (`defaults.soundModel`: Automatic, a sound model, or No effects), through the Music Studio's sounds code. The
 * sound lands on the effects lane where the playhead is (one Undo step); it is also kept in the Music Library.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { cancelMusicGeneration } from "../../../../api/music";
import { failureOf } from "../../usePlan";
import { getEffectsInfo, makeEffect, type EffectsInfo } from "./timelineApi";
import { AUTOMATIC, NO_MODEL, choiceOf, clock, effectSeconds, pickerValue } from "./timelineLogic";
import { RunTime } from "./RunTime";

export interface EffectsCardProps {
  projectId: string;
  revision: number;
  playheadS: number;
  heldBy: string | null;
  disabled: boolean;
  onChooseModel: (choice: string | null) => void;
  onChanged: () => Promise<void> | void;
  /** Opens Music > Models, where the sound model is got (as the Music card does, design review m4). */
  onOpenModels?: () => void;
}

const DEFAULT_SECONDS = 4;

export function EffectsCard({ projectId, revision, playheadS, heldBy, disabled, onChooseModel, onChanged, onOpenModels }: EffectsCardProps) {
  const { t } = useTranslation("studio");
  const [info, setInfo] = useState<EffectsInfo | null>(null);
  const [caption, setCaption] = useState("");
  const [seconds, setSeconds] = useState(DEFAULT_SECONDS);
  const [making, setMaking] = useState<number | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    getEffectsInfo(projectId, seconds)
      .then((next) => {
        if (live) setInfo(next);
      })
      .catch((err: unknown) => {
        if (live) setProblem(failureOf(err).message);
      });
    return () => {
      live = false;
    };
  }, [projectId, revision, seconds]);

  const choice = info?.choice ?? null;
  const none = choice === NO_MODEL;
  const model = info?.model ?? null;
  const off = disabled || heldBy !== null || making !== null;

  async function make() {
    const words = caption.trim();
    if (!words) return;
    const at = Math.max(0, Math.round(playheadS * 100) / 100);
    setMaking(at);
    setProblem(null);
    try {
      await makeEffect(projectId, { caption: words, seconds: effectSeconds(seconds, model), at });
      setCaption("");
    } catch (err) {
      const failed = failureOf(err);
      setProblem(failed.message === "cancelled" ? t("flow.timeline.effects.cancelled", { defaultValue: "Stopped. No sound was made." }) : failed.message);
    } finally {
      setMaking(null);
      await onChanged();
    }
  }

  return (
    <section className="flow-timeline__card" aria-labelledby="flow-effects-title">
      <h3 id="flow-effects-title">{t("flow.timeline.effects.title", { defaultValue: "Effects" })}</h3>
      <label className="flow-timeline__field">
        <span className="eyebrow">{t("flow.timeline.effects.model", { defaultValue: "Model" })}</span>
        <select className="text-input" value={pickerValue(choice)} disabled={disabled || making !== null || !info} onChange={(event) => onChooseModel(choiceOf(event.target.value))}>
          <option value={AUTOMATIC}>
            {choice === null && model
              ? t("flow.timeline.automaticWith", { defaultValue: "Automatic ({model})", model: model.name })
              : t("flow.timeline.automatic", { defaultValue: "Automatic" })}
          </option>
          {(info?.models ?? []).map((row) => (
            <option key={row.id} value={row.id}>
              {row.ready ? row.name : t("flow.timeline.notReady", { defaultValue: "{model} (not ready)", model: row.name })}
            </option>
          ))}
          <option value={NO_MODEL}>{t("flow.timeline.effects.none", { defaultValue: "No effects" })}</option>
        </select>
      </label>
      {none ? (
        <p className="muted-text">{t("flow.timeline.effects.noneLine", { defaultValue: "No effects made in this film. The clips keep their own sound when it is on." })}</p>
      ) : (
        <>
          {info && !model ? (
            // One sentence and the way to get it, as on the Music card (design review m4).
            <div className="callout warning" role="note">
              <p>
                {info.needed
                  ? t("flow.timeline.effects.needsGet", { defaultValue: "No sound model is installed yet. Get {model} under Music and Audio > Models.", model: info.needed.name })
                  : t("flow.timeline.effects.noModel", { defaultValue: "No sound model can run here. Install one under Music and Audio > Models." })}
              </p>
              {onOpenModels ? (
                <button type="button" className="secondary-button" onClick={onOpenModels}>
                  {t("flow.overview.models.openMusic", { defaultValue: "Open Music and Audio Models" })}
                </button>
              ) : null}
            </div>
          ) : null}
          <label className="flow-timeline__field">
            <span className="eyebrow">{t("flow.timeline.effects.describe", { defaultValue: "Describe a sound" })}</span>
            <input
              type="text"
              className="text-input"
              maxLength={300}
              value={caption}
              placeholder={t("flow.timeline.effects.hint", { defaultValue: "Stone grinding as a gate opens" })}
              disabled={making !== null}
              onChange={(event) => setCaption(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !off && model && caption.trim()) {
                  event.preventDefault();
                  void make();
                }
              }}
            />
          </label>
          <div className="flow-timeline__actions">
            <label className="flow-timeline__count">
              <span className="eyebrow">{t("flow.timeline.effects.seconds", { defaultValue: "Seconds" })}</span>
              <input
                type="number"
                className="text-input"
                min={model?.minSeconds ?? 1}
                max={model?.maxSeconds ?? 120}
                step={0.5}
                value={seconds}
                disabled={making !== null}
                onChange={(event) => setSeconds(effectSeconds(Number(event.target.value), model))}
              />
            </label>
            <button type="button" className="secondary-button" disabled={off || !model || !caption.trim()} title={heldBy ?? undefined} onClick={() => void make()}>
              {t("flow.timeline.effects.make", { defaultValue: "Make it at {time}", time: clock(playheadS) })}
            </button>
          </div>
          {model && info?.estimate ? (
            <RunTime
              what={t("flow.timeline.effects.one", { defaultValue: "One effect with {model}", model: model.name })}
              seconds={info.estimate.seconds}
              basis={info.estimate.basis}
              runs={info.estimate.runs}
            />
          ) : null}
          {making !== null ? (
            <div className="flow-timeline__making" role="status">
              <span>{t("flow.timeline.effects.making", { defaultValue: "Making the sound for {time}…", time: clock(making) })}</span>
              <button type="button" className="secondary-button small-button" onClick={() => void cancelMusicGeneration()}>
                {t("flow.timeline.stop", { defaultValue: "Stop" })}
              </button>
            </div>
          ) : null}
        </>
      )}
      {problem ? <p className="callout warning" role="alert">{problem}</p> : null}
    </section>
  );
}
