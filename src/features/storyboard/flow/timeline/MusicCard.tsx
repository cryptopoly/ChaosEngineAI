/**
 * The Timeline step's Music card: the film's music made inside the project. The model picker writes
 * `defaults.musicModel` (Automatic, a model, or No music); the words start from the brief's music sentences and the
 * writer can write them from the brief; 1, 2 or 4 takes are made in one run (each as long as the film plus 10 s);
 * a take is played here and "Use this" puts it on the music lane at 0, faded out, in place of the take there before.
 */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { cancelMusicGeneration, getMusicProgress } from "../../../../api/music";
import { PauseIcon, PlayIcon } from "../../../../components/icons/ActionIcons";
import { MusicIcon } from "../../../../components/icons/SidebarIcons";
import type { MusicProgressSnapshot } from "../../../../types";
import { runMessage } from "../../../../utils/saidText";
import { LicenceAttribution } from "../../../music/aceMusic";
import { failureOf } from "../../usePlan";
import { makeScoreTakes, pickScoreTake, TAKE_COUNTS, writeScoreWords, type ScoreInfo, type TakeCount } from "./timelineApi";
import { AUTOMATIC, NO_MODEL, choiceOf, pickerValue, rowOf, runSeconds, startingWords } from "./timelineLogic";
import { RunTime } from "./RunTime";
import { useTakePlayer } from "./useTakePlayer";
import { WriterPick } from "../rest/DoTheRest";

export interface MusicCardProps {
  projectId: string;
  revision: number;
  info: ScoreInfo | null;
  /** Why the music could not be read, when it could not. */
  infoError: string | null;
  /** A sentence that keeps the buttons off (the lead holds the project, a batch runs), or null. */
  heldBy: string | null;
  disabled: boolean;
  onChooseModel: (choice: string | null) => void;
  /** The project and the music were changed by the backend: read both again. */
  onChanged: () => Promise<void> | void;
  onOpenUrl: (url: string) => void;
  /** The music in the film was placed by "Do the rest for me": its take is marked "Writer's pick". */
  writerPick?: boolean;
  /** Opens Music > Models, where a music model is got (m12). */
  /** Opens Music Models with the model the film needs, which that page offers first. */
  onOpenModels?: (pick?: string) => void;
}

const PROGRESS_POLL_MS = 1500;

export function MusicCard({ projectId, revision, info, infoError, heldBy, disabled, onChooseModel, onChanged, onOpenUrl, writerPick = false, onOpenModels }: MusicCardProps) {
  const { t } = useTranslation("studio");
  const [words, setWords] = useState("");
  const edited = useRef(false);
  const [count, setCount] = useState<TakeCount>(2);
  const [making, setMaking] = useState<TakeCount | null>(null);
  const [progress, setProgress] = useState<MusicProgressSnapshot | null>(null);
  const [writing, setWriting] = useState(false);
  const [note, setNote] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [picking, setPicking] = useState<string | null>(null);
  const player = useTakePlayer();

  // The words start from the newest take's (else the brief's) until the owner types or the writer writes.
  useEffect(() => {
    if (!edited.current && info) setWords(startingWords(info));
  }, [info]);

  // While takes are made, the music job's own progress line.
  useEffect(() => {
    if (making === null) {
      setProgress(null);
      return;
    }
    let live = true;
    const read = () =>
      getMusicProgress()
        .then((next) => {
          if (live) setProgress(next);
        })
        .catch(() => undefined);
    void read();
    const timer = window.setInterval(read, PROGRESS_POLL_MS);
    return () => {
      live = false;
      window.clearInterval(timer);
    };
  }, [making]);

  const choice = info?.choice ?? null;
  const none = choice === NO_MODEL;
  const off = disabled || heldBy !== null || making !== null;
  const model = info?.model ?? null;
  const takes = info?.takes ?? [];
  const licence = rowOf(info?.models ?? [], model?.id);

  async function make() {
    if (!words.trim()) return;
    setMaking(count);
    setProblem(null);
    setNote(null);
    try {
      await makeScoreTakes(projectId, { count, caption: words.trim(), modelId: model?.id });
      edited.current = false;
    } catch (err) {
      const failed = failureOf(err);
      setProblem(failed.message === "cancelled" ? t("flow.timeline.music.cancelled", { defaultValue: "Stopped. No take was made." }) : failed.message);
    } finally {
      setMaking(null);
      await onChanged();
    }
  }

  async function write() {
    setWriting(true);
    setProblem(null);
    setNote(null);
    try {
      const out = await writeScoreWords(projectId);
      edited.current = true;
      setWords(out.words);
      setNote(t("flow.timeline.music.written", { defaultValue: "Written by {model} in {seconds} s. Change anything before you make the takes.", model: out.model, seconds: out.seconds }));
    } catch (err) {
      setProblem(failureOf(err).message);
    } finally {
      setWriting(false);
    }
  }

  async function pick(id: string | null) {
    setPicking(id ?? "");
    setProblem(null);
    try {
      await pickScoreTake(projectId, id, revision);
    } catch (err) {
      setProblem(failureOf(err).message);
    } finally {
      setPicking(null);
      await onChanged();
    }
  }

  const time = info?.estimate ? runSeconds(info.estimate, count) : null;
  // ACE Music's figure on a Mac is its makers' own, from one fast Mac: said here as in Music Studio.
  const makersTime = time != null && licence?.attribution === "ACE Music" && info?.estimate?.basis === "estimated"
    && info.estimate.lane === "mlx";
  const takesWord = t("flow.timeline.music.takes", { defaultValue: "{n, plural, one {# take} other {# takes}}", n: count });

  return (
    <section className="flow-timeline__card" id="flow-music-card" aria-labelledby="flow-music-title">
      <h3 id="flow-music-title">{t("flow.timeline.music.title", { defaultValue: "Music" })}</h3>
      <label className="flow-timeline__field">
        <span className="eyebrow">{t("flow.timeline.music.model", { defaultValue: "Model" })}</span>
        <select
          className="text-input"
          value={pickerValue(choice)}
          disabled={disabled || making !== null || !info}
          onChange={(event) => onChooseModel(choiceOf(event.target.value))}
        >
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
          <option value={NO_MODEL}>{t("flow.timeline.music.none", { defaultValue: "No music" })}</option>
        </select>
      </label>
      {infoError ? <p className="callout warning" role="alert">{infoError}</p> : null}
      {none ? (
        <p className="muted-text">{t("flow.timeline.music.noneLine", { defaultValue: "No music in this film." })}</p>
      ) : info ? (
        <>
          {!model ? (
            <div className="callout warning" role="note">
              <p>
                {info.needed
                  ? t("flow.timeline.music.needs", { defaultValue: "No music model is installed yet. Get {model} under Music and Audio > Models.", model: info.needed.name })
                  : t("flow.timeline.music.noModel", { defaultValue: "No music model can run here. {reason}", reason: info.reason ?? "" })}
              </p>
              {onOpenModels ? (
                <button type="button" className="secondary-button" onClick={() => onOpenModels(info.needed?.id)}>
                  {t("flow.overview.models.openMusic", { defaultValue: "Open Music and Audio Models" })}
                </button>
              ) : null}
            </div>
          ) : null}
          <label className="flow-timeline__field">
            <span className="eyebrow">{t("flow.timeline.music.words", { defaultValue: "The music in words" })}</span>
            <textarea
              className="text-area"
              rows={4}
              maxLength={512}
              value={words}
              placeholder={t("flow.timeline.music.wordsHint", { defaultValue: "Instruments, mood, tempo, where it builds and how it ends." })}
              disabled={making !== null}
              onChange={(event) => {
                edited.current = true;
                setWords(event.target.value);
              }}
            />
          </label>
          <div className="flow-timeline__actions">
            <button type="button" data-starts-work="" className="secondary-button" disabled={off || writing} onClick={() => void write()}>
              {writing ? t("flow.timeline.music.writing", { defaultValue: "Writing…" }) : t("flow.timeline.music.write", { defaultValue: "Write it from the brief" })}
            </button>
          </div>
          {note ? <p className="muted-text" role="status">{note}</p> : null}
          <p className="muted-text">
            {t("flow.timeline.music.length", {
              defaultValue: "{seconds} s: the film's {film} s and {spare} s more, faded out at the end, so the music never stops before the film does.",
              seconds: info.seconds,
              film: Math.round(info.filmSeconds),
              spare: info.spareSeconds,
            })}
          </p>
          <div className="flow-timeline__actions">
            <label className="flow-timeline__count">
              <span className="eyebrow">{t("flow.timeline.music.count", { defaultValue: "Takes" })}</span>
              <select className="text-input" value={count} disabled={making !== null} onChange={(event) => setCount(Number(event.target.value) as TakeCount)}>
                {TAKE_COUNTS.map((n) => (
                  <option key={n} value={n}>{n}</option>
                ))}
              </select>
            </label>
            {/* Bright until a take is in the film; then Next is the step's one bright button (review M4). */}
            <button type="button" data-starts-work="" className={takes.some((take) => take.onLane) ? "secondary-button" : "primary-button"} disabled={off || !model || !words.trim()} title={heldBy ?? undefined} onClick={() => void make()}>
              <MusicIcon width={14} height={14} aria-hidden="true" />
              {takes.length
                ? t("flow.timeline.music.makeMore", { defaultValue: "{n, plural, one {Make # more take} other {Make # more takes}}", n: count })
                : t("flow.timeline.music.make", { defaultValue: "{n, plural, one {Make # take} other {Make # takes}}", n: count })}
            </button>
          </div>
          {model && info.estimate ? <RunTime what={takesWord} seconds={time} basis={info.estimate.basis} runs={info.estimate.runs} /> : null}
          {makersTime ? (
            <p className="muted-text">
              {t("musicStudio.aceMusicTime", { defaultValue: "The makers of ACE Music timed this on an M5 Max. Other Macs take longer, some more than ten times as long." })}
            </p>
          ) : null}
          {licence?.attribution ? (
            <LicenceAttribution licence={{ attribution: licence.attribution, attributionUrl: licence.attributionUrl ?? undefined }} onOpenExternalUrl={onOpenUrl} />
          ) : null}
          {making !== null ? (
            <div className="flow-timeline__making" role="status">
              <span>
                {t("flow.timeline.music.makingTakes", { defaultValue: "{n, plural, one {Making # take…} other {Making # takes…}}", n: making })}
                {progress?.active && progress.message ? ` ${runMessage(progress)}` : ""}
                {progress?.active && progress.totalSteps > 0 ? ` (${progress.step}/${progress.totalSteps})` : ""}
              </span>
              <button type="button" className="secondary-button small-button" onClick={() => void cancelMusicGeneration()}>
                {t("flow.timeline.stop", { defaultValue: "Stop" })}
              </button>
            </div>
          ) : null}
          {problem ? <p className="callout warning" role="alert">{problem}</p> : null}
          {player.error ? <p className="callout warning" role="alert">{player.error}</p> : null}
          {takes.length ? (
            <ol className="flow-timeline__takes" aria-label={t("flow.timeline.music.takesList", { defaultValue: "Music takes" })}>
              {takes.map((take, index) => {
                const playing = player.playingId === take.id;
                const name = t("flow.timeline.music.take", { defaultValue: "Take {n}", n: index + 1 });
                return (
                  <li key={take.id} className={`flow-timeline__take${take.onLane ? " is-picked" : ""}`}>
                    <button
                      type="button"
                      className="icon-button"
                      aria-label={playing ? t("flow.timeline.music.pause", { defaultValue: "Pause {take}", take: name }) : t("flow.timeline.music.play", { defaultValue: "Play {take}", take: name })}
                      disabled={take.missing || player.loadingId === take.id}
                      onClick={() => player.toggle(take.id)}
                    >
                      {playing ? <PauseIcon width={14} height={14} /> : <PlayIcon width={14} height={14} />}
                    </button>
                    <span className="flow-timeline__take-name">
                      <strong>{name}</strong>
                      <span className="muted-text">
                        {[take.seconds ? `${Math.round(take.seconds)} s` : null, take.modelName].filter(Boolean).join(" · ")}
                      </span>
                      {take.onLane && writerPick ? <WriterPick /> : null}
                    </span>
                    <button
                      type="button"
                      className={`${take.onLane ? "primary-button" : "secondary-button"} small-button`}
                      aria-pressed={take.onLane}
                      disabled={off || take.missing || picking !== null || take.onLane}
                      onClick={() => void pick(take.id)}
                    >
                      {take.onLane ? t("flow.timeline.music.inFilm", { defaultValue: "In the film" }) : t("flow.timeline.music.use", { defaultValue: "Use this" })}
                    </button>
                  </li>
                );
              })}
            </ol>
          ) : null}
          {takes.some((take) => take.onLane) ? (
            <button type="button" className="link-button" disabled={off || picking !== null} onClick={() => void pick(null)}>
              {t("flow.timeline.music.takeOut", { defaultValue: "Take the music out of the film" })}
            </button>
          ) : null}
        </>
      ) : (
        <p className="muted-text">{t("flow.timeline.loading", { defaultValue: "Reading…" })}</p>
      )}
    </section>
  );
}
