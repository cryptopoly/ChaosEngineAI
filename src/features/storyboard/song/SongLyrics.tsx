/**
 * The song's lyrics and "Time the lyrics" (S-M2): one caption line per lyric line, saved with `edit_song` when the box
 * loses focus; timing from the song's sections, or by speech-to-text when it is installed here (the backend says so,
 * and why not). The captions land on the song's mixer clip, so burn-in and the .srt are the Export switches.
 */
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { getLyricsSpeechStatus, makeStoryboardLyricCaptions, transcribeStoryboardLyrics } from "../../../api/storyboard";
import type { StoryboardSong } from "../../../types";
import type { UseStoryboardResult } from "../useStoryboard";
import { useUnsavedText } from "../useUnsavedText";
import { clock, lyricsToLines, sameLines, songLonger } from "./songLogic";

type Timing = "auto" | "sections" | "speech";

export interface SongLyricsProps {
  story: UseStoryboardResult;
  song: StoryboardSong;
  projectId: string;
  /** The shots' seconds added up: a longer song gets a note beside "Time the lyrics" and the cut plan offered there. */
  filmSeconds?: number;
  onCutPlan?: () => void;
  cutDisabled?: boolean;
}

export function SongLyrics({ story, song, projectId, filmSeconds, onCutPlan, cutDisabled }: SongLyricsProps) {
  const { t } = useTranslation("studio");
  const [text, setText] = useState(song.lyrics.join("\n"));
  const saved = useRef(song.lyrics);
  const [speech, setSpeech] = useState<{ ready: boolean; reason: string | null } | null>(null);
  const [timing, setTiming] = useState<Timing>("auto");
  const [working, setWorking] = useState(false);
  const [result, setResult] = useState<{ used: "sections" | "speech"; notes: string[] } | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  useEffect(() => {
    // Take lyrics that changed elsewhere (Undo, the agent), unless the box holds typing not saved yet.
    setText((current) => (sameLines(lyricsToLines(current), saved.current) ? song.lyrics.join("\n") : current));
    saved.current = song.lyrics;
  }, [song.lyrics]);

  useEffect(() => {
    let live = true;
    getLyricsSpeechStatus()
      .then((status) => live && setSpeech(status))
      .catch(() => live && setSpeech({ ready: false, reason: null }));
    return () => {
      live = false;
    };
  }, []);

  const unsaved = useUnsavedText("song:lyrics", {
    text,
    dirty: !sameLines(lyricsToLines(text), saved.current),
    send: (value) => story.op("edit_song", { lyrics: lyricsToLines(value) }),
    restore: setText,
  });

  function save() {
    const lines = lyricsToLines(text);
    if (sameLines(lines, saved.current)) return;
    saved.current = lines;
    unsaved.save(text);
  }

  // Not disabled while the project is busy: the op queue runs the timing after the lyrics' blur-save (busyGate.ts).
  // B1569: with no lyrics, "Write them down from the song" asks the speech-to-text for a first draft, timed too.
  async function time(transcribe = false) {
    if (!story.call) return;
    setWorking(true);
    setProblem(null);
    setResult(null);
    const answer: { used: "sections" | "speech"; notes: string[] }[] = [];
    try {
      await story.call(async (id, revision) => {
        const reply = transcribe
          ? await transcribeStoryboardLyrics(id, { revision })
          : await makeStoryboardLyricCaptions(id, { revision, timing });
        answer.push({ used: reply.timing, notes: reply.notes });
        return reply;
      });
      if (answer[0]) setResult(answer[0]);
    } catch (err) {
      // A 409 "no-stt" says why speech timing cannot run here; every other refusal is shown in its own words too.
      setProblem(err instanceof Error ? err.message : String(err));
    } finally {
      setWorking(false);
    }
  }

  const lines = lyricsToLines(text);
  const noClip = !song.clipId;
  return (
    <div className="song-lyrics">
      <label className="eyebrow" htmlFor={`song-lyrics-${projectId}`}>{t("board.song.lyrics", { defaultValue: "Lyrics" })}</label>
      <textarea
        id={`song-lyrics-${projectId}`}
        className="text-area song-lyrics__box"
        rows={5}
        value={text}
        placeholder={t("board.song.lyricsPlaceholder", { defaultValue: "One caption line per line. Leave out [verse] and other tags." })}
        onChange={(event) => setText(event.target.value)}
        onBlur={save}
      />
      {unsaved.notice}
      <div className="song-lyrics__row">
        <label className="song-lyrics__timing">
          <span>{t("board.song.timing", { defaultValue: "Timing" })}</span>
          <select className="text-input" value={timing} onChange={(event) => setTiming(event.target.value as Timing)}>
            <option value="auto">{t("board.song.timingAuto", { defaultValue: "Automatic" })}</option>
            <option value="sections">{t("board.song.timingSections", { defaultValue: "From the sections" })}</option>
            <option value="speech" disabled={speech !== null && !speech.ready}>{t("board.song.timingSpeech", { defaultValue: "By ear (speech-to-text)" })}</option>
          </select>
        </label>
        {lines.length === 0 && speech?.ready && !noClip ? (
          <button type="button" className="secondary-button" disabled={working} onClick={() => void time(true)}
            title={t("board.song.transcribeTitle", { defaultValue: "Writes the lyrics down from the song with speech-to-text, timed as captions. Sung words are hard to recognise: correct them afterwards." })}>
            {working ? t("board.song.transcribing", { defaultValue: "Listening to the song…" }) : t("board.song.transcribe", { defaultValue: "Write them down from the song" })}
          </button>
        ) : (
          <button type="button" className="secondary-button" disabled={working || lines.length === 0 || noClip} onClick={() => void time()}>
            {working ? t("board.song.timingWorking", { defaultValue: "Timing the lyrics…" }) : t("board.song.timeLyrics", { defaultValue: "Time the lyrics" })}
          </button>
        )}
      </div>
      {songLonger(song.seconds, filmSeconds) ? (
        <div className="song-lyrics__longer">
          <p className="muted-text">
            {t("board.song.longerThanFilm", {
              defaultValue: "The song runs {song}; the shots add up to {film}. Lines after {film} do not show until the film is that long.",
              song: clock(song.seconds),
              film: clock(filmSeconds ?? 0),
            })}
          </p>
          {onCutPlan ? (
            <button type="button" className="secondary-button" disabled={cutDisabled} onClick={onCutPlan}>
              {t("board.song.cutSongIntoShots", { defaultValue: "Cut the song into shots" })}
            </button>
          ) : null}
        </div>
      ) : null}
      {speech && !speech.ready && speech.reason && !result ? <p className="muted-text">{speech.reason}</p> : null}
      {noClip ? <p className="muted-text">{t("board.song.noClip", { defaultValue: "The song is not on the mixer, so there is no clip to put captions on. Attach it again with the mixer on." })}</p> : null}
      {problem ? <p className="plan-error" role="alert">{problem}</p> : null}
      {result ? (
        <div className="song-lyrics__done" role="status">
          <p>
            {result.used === "speech"
              ? t("board.song.timedSpeech", { defaultValue: "Timed by ear. The lines are captions on the song's clip on the Timeline; Undo takes them off." })
              : t("board.song.timedSections", { defaultValue: "Timed from the sections. The lines are captions on the song's clip on the Timeline; Undo takes them off." })}
          </p>
          {result.notes.map((note) => (
            <p key={note} className="muted-text">{note}</p>
          ))}
        </div>
      ) : null}
    </div>
  );
}
