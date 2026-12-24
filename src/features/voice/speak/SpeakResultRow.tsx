import { useState } from "react";
import { useTranslation } from "react-i18next";
import { clipSaved } from "./speakRun";
import { SendToStoryboardMenu } from "../../../components/SendToStoryboardMenu";
import { encodeMp3, getLibraryAudio, getLibraryItem, revealModelPath, saveSpeech } from "../../../api";
import type { TabId, VoiceEntryKind } from "../../../types";
import { shotTitleFrom, type SendItem } from "../../storyboard/sendToStoryboardLogic";
import { useSendToStoryboard } from "../../storyboard/useSendToStoryboard";
import { saveFile } from "../../../utils/saveFile";
import { clipFileName, firstWords, formatClock } from "../audio";

export interface SpeakOutput {
  url: string;
  blob: Blob;
  durationS: number;
  text: string;
  voice: string;
  /** Display name and kind, stored with the Library item. */
  voiceName: string;
  voiceKind: VoiceEntryKind;
  speed: number;
  /** Made with a cloned voice: labelled as AI-made, watermarked and already in the Library. */
  cloned: boolean;
  /** Set once the clip is in the Library: every Speak result is saved there automatically. */
  libraryId: string | null;
  /** The seed all of it was made with; null for the quick voices. */
  seed: number | null;
}

/**
 * A finished clip: its first words and voice, audio, length, WAV, MP3, the Library link, Show file and Send to
 * Storyboard. Speak saves every result to the Library, so this row shows "Saved to Library" as a link to it with Show
 * file beside it; Save to Library is only offered again when that automatic save failed. Downloads are named from the
 * first words and the voice.
 */
export function SpeakResultRow({
  output,
  onTabChange,
  onError,
  onOpenLibrary,
  onUseSeed,
}: {
  output: SpeakOutput;
  onTabChange?: (tab: TabId) => void;
  onError: (error: unknown) => void;
  /** Open the Voice Library on Speech. */
  onOpenLibrary?: () => void;
  /** Put the clip's seed into the form; left out while it is there already. */
  onUseSeed?: (seed: number) => void;
}) {
  const { t } = useTranslation("studio");
  const storyboard = useSendToStoryboard((tab) => onTabChange?.(tab));
  const savedId = output.libraryId;
  const [busyExport, setBusyExport] = useState(false);
  const fail = (err: unknown) => onError(err);

  const exportMp3 = async () => {
    setBusyExport(true);
    try {
      const blob = output.cloned && output.libraryId ? await getLibraryAudio(output.libraryId, "mp3") : await encodeMp3(output.blob);
      saveFile(blob, clipFileName(output.text, output.voiceName, "mp3"));
    } catch (err) {
      fail(err);
    } finally {
      setBusyExport(false);
    }
  };

  const ensureSaved = async (): Promise<string> => {
    if (savedId) return savedId;
    const item = await saveSpeech(output.blob, {
      text: output.text,
      voice: output.voice,
      speed: output.speed,
      voiceName: output.voiceName,
      voiceKind: output.voiceKind,
    });
    clipSaved(output.url, item.id);
    return item.id;
  };

  const showFile = async () => {
    try {
      const path = savedId ? (await getLibraryItem(savedId)).audioPath : null;
      if (!path) throw new Error(t("voice.speak.noFile", { defaultValue: "This clip has no file to show." }));
      await revealModelPath(path);
    } catch (err) {
      fail(err);
    }
  };

  const heading = firstWords(output.text, 6);
  // The clip may only exist in the browser, so sending it saves it to the Library first and reads the file's place.
  const sendItem: SendItem = {
    kind: "voice",
    label: shotTitleFrom(output.text),
    clonedVoice: output.cloned,
    resolvePath: async () => {
      const path = (await getLibraryItem(await ensureSaved())).audioPath;
      if (!path) throw new Error(t("sendToStoryboard.noFile", { defaultValue: "This item has no file to send." }));
      return path;
    },
  };

  return (
    // tabIndex: a new clip takes the focus that the Cancel button had.
    <div className="voice-studio__result" tabIndex={-1}>
      <p className="muted-text voice-speak__hint">
        {heading.words ? `"${heading.words}${heading.truncated ? "…" : ""}"` : ""}
        {output.voiceName ? ` · ${output.voiceName}` : ""}
        {output.seed !== null ? ` · ${t("voice.speak.summarySeed", { defaultValue: "Seed {n}", n: String(output.seed) })}` : ""}
        {output.seed !== null && onUseSeed ? (
          <>
            {" "}
            <button type="button" className="link-button" onClick={() => onUseSeed(output.seed!)}>
              {t("voice.speakRun.useSeed", { defaultValue: "Use this seed" })}
            </button>
          </>
        ) : null}
      </p>
      <audio controls src={output.url} />
      <div className="button-row">
        <span className="muted-text">{formatClock(output.durationS)}</span>
        {output.cloned ? <span className="badge">{t("voice.clone.tagged", { defaultValue: "Labelled as AI-made" })}</span> : null}
        <button type="button" className="secondary-button" onClick={() => saveFile(output.blob, clipFileName(output.text, output.voiceName, "wav"))}>
          WAV
        </button>
        <button type="button" className="secondary-button" disabled={busyExport} onClick={() => void exportMp3()}>
          {busyExport ? t("voice.speak.encoding", { defaultValue: "Encoding…" }) : "MP3"}
        </button>
        {savedId ? (
          onOpenLibrary ? (
            <button type="button" className="link-button" onClick={onOpenLibrary}>
              {t("voice.savedToLibrary", { defaultValue: "Saved to Library" })}
            </button>
          ) : (
            <span className="muted-text">{t("voice.savedToLibrary", { defaultValue: "Saved to Library" })}</span>
          )
        ) : (
          <button type="button" className="secondary-button" onClick={() => void ensureSaved().catch(fail)}>
            {t("voice.saveToLibrary", { defaultValue: "Save to Library" })}
          </button>
        )}
        {savedId ? (
          <button type="button" className="link-button" onClick={() => void showFile()}>
            {t("voice.speak.showFile", { defaultValue: "Show file" })}
          </button>
        ) : null}
        <SendToStoryboardMenu
          item={sendItem}
          projects={storyboard.projects}
          loaded={storyboard.loaded}
          busy={storyboard.busy}
          notice={storyboard.notice}
          enabled={storyboard.enabled}
          onOpen={() => void storyboard.loadProjects()}
          onDismissNotice={storyboard.dismissNotice}
          onSend={(projectId, target) => storyboard.send(sendItem, projectId, target)}
        />
      </div>
    </div>
  );
}
