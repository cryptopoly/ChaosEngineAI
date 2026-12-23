/**
 * Choose the song for a project (S-M2): a track from the Music library (listed with its length), or an audio file on
 * this machine (typed or picked with the desktop file dialog), with its lyrics when you have them (B1585: pasted here
 * they go with the song; a library track's own lyrics are used when this is left empty). The caller attaches it; the
 * backend checks the bytes and analyses it.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { getMusicLibrary } from "../../../api/music";
import type { MusicLibraryItem } from "../../../types";
import { PathField } from "../PathField";
import { clock } from "./songLogic";

export const SONG_EXTENSIONS = ["wav", "flac", "mp3", "ogg", "m4a", "aac"];

export interface SongAttachProps {
  disabled: boolean;
  onLibrary: (item: MusicLibraryItem, lyrics: string) => void;
  onFile: (path: string, lyrics: string) => void;
}

export function SongAttach({ disabled, onLibrary, onFile }: SongAttachProps) {
  const { t } = useTranslation("studio");
  const [tracks, setTracks] = useState<MusicLibraryItem[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [choice, setChoice] = useState("");
  const [lyrics, setLyrics] = useState("");

  useEffect(() => {
    let live = true;
    getMusicLibrary()
      .then((list) => live && setTracks(list.items.filter((item) => item.kind === "track")))
      .catch(() => {
        if (live) {
          setTracks([]);
          setFailed(true);
        }
      });
    return () => {
      live = false;
    };
  }, []);

  const picked = tracks?.find((item) => item.id === choice) ?? null;
  return (
    <div className="song-attach">
      <div className="song-attach__library">
        <label className="eyebrow" htmlFor="song-library-choice">{t("board.song.fromLibrary", { defaultValue: "From the Music and Audio Library" })}</label>
        {tracks === null ? (
          <p className="muted-text" role="status">{t("board.song.libraryLoading", { defaultValue: "Reading the Music and Audio Library…" })}</p>
        ) : tracks.length === 0 ? (
          <p className="muted-text">
            {failed
              ? t("board.song.libraryFailed", { defaultValue: "The Music and Audio Library could not be read. Choose a file instead." })
              : t("board.song.libraryEmpty", { defaultValue: "No tracks in the Music and Audio Library yet. Make one in the Music and Audio Studio, or choose a file." })}
          </p>
        ) : (
          <div className="path-field__row">
            <select id="song-library-choice" className="text-input" value={choice} disabled={disabled} onChange={(event) => setChoice(event.target.value)}>
              <option value="">{t("board.song.pickTrack", { defaultValue: "Choose a track" })}</option>
              {tracks.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.durationS ? `${item.title || item.id} (${clock(item.durationS)})` : item.title || item.id}
                </option>
              ))}
            </select>
            <button type="button" className="primary-button" disabled={disabled || !picked} onClick={() => picked && onLibrary(picked, lyrics)}>
              {t("board.song.attach", { defaultValue: "Attach" })}
            </button>
          </div>
        )}
      </div>
      <PathField
        label={t("board.song.fromFile", { defaultValue: "Or an audio file (WAV, FLAC, MP3, OGG, M4A)" })}
        buttonLabel={t("board.song.attach", { defaultValue: "Attach" })}
        extensions={SONG_EXTENSIONS}
        disabled={disabled}
        onSubmit={(path) => onFile(path, lyrics)}
      />
      <div className="song-attach__lyrics">
        <label className="eyebrow" htmlFor="song-attach-lyrics">{t("board.song.attachLyrics", { defaultValue: "Lyrics (optional)" })}</label>
        <textarea
          id="song-attach-lyrics"
          className="text-input"
          rows={4}
          maxLength={20000}
          value={lyrics}
          disabled={disabled}
          placeholder={t("board.song.attachLyricsHint", { defaultValue: "Paste the song's words, one line a line. They go with the song when you attach it." })}
          onChange={(event) => setLyrics(event.target.value)}
        />
      </div>
    </div>
  );
}
