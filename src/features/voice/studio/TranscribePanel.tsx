import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Panel } from "../../../components/Panel";
import { getLibraryAudio, getLibraryItem } from "../../../api";
import type { SttModel, VoiceRuntime } from "../../../types";
import { MicSettingsButton } from "../MicSettingsButton";
import { RecordDrop } from "../RecordDrop";
import { formatClock, micErrorMessage } from "../audio";
import { useRecorder } from "../recorder";
import { useVoice } from "../VoiceContext";
import { describeVoiceError } from "../voiceErrorText";
import { sttFindsLanguageItself } from "../voiceLanguages";
import { useVoiceStore, voiceStore } from "../voiceStore";
import { TranscribeSettings, type JobOptions } from "./TranscribeSettings";
import { TranscriptEditor } from "./TranscriptEditor";
import {
  addToTranscribe,
  cancelTranscribeJob,
  clearFinishedJobs,
  openJob,
  openTranscript,
  removeTranscribeJob,
  transcribeAgain,
  transcribeJobs,
  type TranscribeJob,
} from "./transcribeQueue";
import { saveUnsavedTranscript } from "./transcriptSaves";

const ACCEPTED_FILES = "audio/*,video/*,.wav,.mp3,.m4a,.aac,.flac,.ogg,.opus,.webm,.mp4,.mov,.mkv,.m4v,.aiff,.caf";
const MAX_FILE_BYTES = 500 * 1024 * 1024;

/** Prefer a downloaded model, then the recommended one. */
export function pickDefaultSttModel(models: SttModel[], preferred?: string): SttModel | undefined {
  const runnable = models.filter((m) => m.backendInstalled !== false);
  const pool = runnable.length > 0 ? runnable : models;
  const chosen = preferred ? pool.find((m) => m.id === preferred || m.key === preferred) : undefined;
  if (chosen) return chosen;
  const recommended = pool.find((m) => m.default);
  if (recommended?.installed) return recommended;
  return pool.find((m) => m.installed) ?? recommended ?? pool[0];
}

export interface OpenRequest {
  id: string;
  /** Changes on every request, so opening the same item twice works. */
  nonce: number;
}

export interface TranscribePanelProps {
  runtime: VoiceRuntime;
  openRequest: OpenRequest | null;
  onSendToChat: (text: string) => void;
  onOpenModels: () => void;
}

/** What was chosen above the drop area, once something was; null for the saved defaults. */
const chosenOptions = voiceStore<JobOptions | null>(null);

// A transcript that another page asked for is opened once, not again on each visit.
let openedNonce = 0;

export function TranscribePanel({ runtime, openRequest, onSendToChat, onOpenModels }: TranscribePanelProps) {
  const { t } = useTranslation("studio");
  const { settings, platform, saveSettings } = useVoice();
  const [defaults] = useState<JobOptions>(() => ({
    model: pickDefaultSttModel(runtime.sttModels, settings.sttModel)?.id ?? "",
    language: settings.language,
    translate: false,
    speakers: false,
    speakerCount: 0,
  }));
  const options = useVoiceStore(chosenOptions) ?? defaults;
  const setOptions = chosenOptions.set;
  const jobs = useVoiceStore(transcribeJobs);
  const open = useVoiceStore(openTranscript);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [remember, setRemember] = useState(false);
  const [now, setNow] = useState(Date.now());
  const modelSelect = useRef<HTMLSelectElement | null>(null);
  const languageSelect = useRef<HTMLSelectElement | null>(null);

  const model = runtime.sttModels.find((m) => m.id === options.model);
  const canTranslate = model?.translate === true;
  const findsLanguage = sttFindsLanguageItself(model?.key);

  // Change the model or language; once "Remember as default" is ticked, the change is saved as the default too
  // (Chat's Dictate and voice calls read the same two settings).
  const persistDefault = async (next: Pick<JobOptions, "model" | "language">) => {
    const picked = runtime.sttModels.find((m) => m.id === next.model);
    try {
      await saveSettings({ sttModel: picked?.key ?? picked?.id ?? "", language: next.language });
    } catch (err) {
      setError(describeVoiceError(err).sentence);
    }
  };
  const change = (patch: Partial<Pick<JobOptions, "model" | "language">>) => {
    const next = { ...options, ...patch };
    setOptions(next);
    if (remember) void persistDefault(next);
  };

  useEffect(() => {
    if (!options.model) {
      const picked = pickDefaultSttModel(runtime.sttModels, settings.sttModel)?.id ?? "";
      if (picked) setOptions({ ...options, model: picked });
    }
  }, [options, runtime.sttModels, setOptions, settings.sttModel]);

  const running = jobs.some((j) => j.status === "running");
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => setNow(Date.now()), 500);
    return () => window.clearInterval(timer);
  }, [running]);

  const audio = open?.audio ?? null;
  useEffect(() => {
    const url = audio ? URL.createObjectURL(audio) : null;
    setAudioUrl(url);
    return () => {
      if (url) URL.revokeObjectURL(url);
    };
  }, [audio]);

  // Open a Library item sent here from the Library page.
  useEffect(() => {
    if (!openRequest || openRequest.nonce === openedNonce) return;
    let cancelled = false;
    void (async () => {
      try {
        const item = await getLibraryItem(openRequest.id);
        const sound = item.audio ? await getLibraryAudio(item.id).catch(() => null) : null;
        if (cancelled) return;
        openedNonce = openRequest.nonce;
        openTranscript.set({ item, audio: sound });
      } catch (err) {
        if (!cancelled) setError(describeVoiceError(err).sentence);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [openRequest]);

  /** What a file or recording is transcribed with: the settings above, without what this model or computer cannot do. */
  const jobOptions = { ...options, translate: options.translate && canTranslate, speakers: options.speakers && runtime.speakersAvailable };

  const onFiles = (files: File[]) => {
    const refused = files.flatMap(({ name, size }) =>
      size > MAX_FILE_BYTES
        ? [t("voice.transcribe.tooBig", { defaultValue: "{name} is larger than 500 MB.", name })]
        : size === 0
          ? [t("voice.recorder.emptyFile", { defaultValue: "{name} is empty.", name })]
          : [],
    );
    setError(refused.length > 0 ? refused.join(" ") : null);
    addToTranscribe(
      files.filter(({ size }) => size > 0 && size <= MAX_FILE_BYTES).map((file) => ({ blob: file, name: file.name })),
      jobOptions,
    );
  };

  const recorder = useRecorder({
    onRecording: ({ blob, seconds, end }) => {
      const stamp = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
      const name = `${t("voice.transcribe.recordingName", { defaultValue: "Recording" })} ${stamp}.wav`;
      if (seconds === 0) {
        setError(t("voice.recorder.emptyFile", { defaultValue: "{name} is empty.", name }));
        return;
      }
      const note =
        end === "left"
          ? t("voice.recorder.endedByLeaving", { defaultValue: "The recording ended when this page was left." })
          : end === "limit"
            ? t("voice.recorder.endedByLimit", { defaultValue: "The recording ended at its limit of 15 minutes." })
            : undefined;
      addToTranscribe([{ blob, name, note }], jobOptions);
    },
    onError: (err) => setError(micErrorMessage(err, platform)),
  });
  const phase = useVoiceStore(recorder.store, (state) => state.phase);
  useEffect(() => {
    if (phase === "starting") setError(null);
  }, [phase]);

  const show = async (job: TranscribeJob) => {
    try {
      await openJob(job);
    } catch (err) {
      setError(describeVoiceError(err).sentence);
    }
  };

  // The button an error offers beside Try again: point at the setting to change, or go where the part is added.
  const runErrorAction = (job: TranscribeJob) => {
    switch (job.error?.action) {
      case "pick-another-language":
        languageSelect.current?.focus();
        break;
      case "pick-another-model":
      case "smaller-model":
        modelSelect.current?.focus();
        break;
      default:
        onOpenModels();
    }
  };

  const statusText = (job: TranscribeJob) => {
    switch (job.status) {
      case "queued":
        return t("voice.queue.queued", { defaultValue: "Waiting" });
      case "running":
        return `${t("voice.queue.running", { defaultValue: "Transcribing" })} ${formatClock((now - (job.startedAt ?? now)) / 1000)}`;
      case "done":
        return job.seconds != null
          ? t("voice.queue.doneIn", { defaultValue: "Done in {s} s", s: job.seconds.toFixed(1) })
          : t("voice.queue.done", { defaultValue: "Done" });
      case "cancelled":
        return t("voice.queue.cancelled", { defaultValue: "Cancelled" });
      default:
        return job.error?.sentence ?? t("voice.queue.failed", { defaultValue: "Failed" });
    }
  };

  return (
    <>
      <Panel
        title={t("voice.transcribe.title", { defaultValue: "Transcribe" })}
        subtitle={t("voice.transcribe.subtitleLibrary", { defaultValue: "Record, or drop audio and video files. Transcripts are kept in the Library." })}
      >
        <div className="voice-studio">
          <TranscribeSettings
            runtime={runtime}
            options={options}
            model={model}
            canTranslate={canTranslate}
            findsLanguage={findsLanguage}
            remember={remember}
            modelSelect={modelSelect}
            languageSelect={languageSelect}
            onChange={change}
            onOptions={setOptions}
            onRemember={(on) => {
              setRemember(on);
              if (on) void persistDefault(options);
            }}
            onOpenModels={onOpenModels}
          />

          <RecordDrop
            recorder={recorder}
            recordLabel={t("voice.record", { defaultValue: "Record" })}
            hint={t("voice.transcribe.hintQueue", { defaultValue: "Record, or drop files here (several at once is fine)." })}
            chooseLabel={t("voice.transcribe.chooseFiles", { defaultValue: "Choose files" })}
            types={t("voice.transcribe.fileTypes", { defaultValue: "WAV, MP3, M4A, FLAC, OGG, MP4, MOV and more" })}
            accept={ACCEPTED_FILES}
            multiple
            onFiles={onFiles}
          />

          {error ? (
            <p className="voice-error" role="alert">
              {error}
            </p>
          ) : null}
          <MicSettingsButton error={error} platform={platform} />

          {jobs.length > 0 ? (
            <ul className="voice-queue" aria-label={t("voice.queue.title", { defaultValue: "Queue" })}>
              {jobs.map((job) => (
                <li key={job.id} className={`voice-queue__item voice-queue__item--${job.status}${open && open.item.id === (job.unsaved?.id ?? job.libraryId) ? " voice-queue__item--open" : ""}`}>
                  <span className="voice-queue__name" title={job.name}>
                    {job.name}
                  </span>
                  <span className="voice-queue__status" title={job.note}>
                    {statusText(job)}
                    {job.note ? ` · ${job.note}` : ""}
                  </span>
                  <span className="voice-queue__actions">
                    {job.status === "done" ? (
                      <button type="button" className="link-button" onClick={() => void show(job)}>
                        {t("voice.queue.open", { defaultValue: "Open" })}
                      </button>
                    ) : job.status === "queued" || job.status === "running" ? (
                      <button type="button" className="link-button" onClick={() => cancelTranscribeJob(job.id)}>
                        {t("voice.cancel", { defaultValue: "Cancel" })}
                      </button>
                    ) : (
                      <button type="button" className="link-button" onClick={() => transcribeAgain(job.id, jobOptions)}>
                        {t("voice.recorder.tryAgain", { defaultValue: "Try again" })}
                      </button>
                    )}
                    {job.status === "error" || job.status === "cancelled" || job.unsaved ? (
                      <button type="button" className="link-button" onClick={() => removeTranscribeJob(job.id)}>
                        {t("voice.queue.remove", { defaultValue: "Remove" })}
                      </button>
                    ) : null}
                  </span>
                  {job.unsaved ? (
                    <span className="voice-queue__error voice-error" role="alert">
                      {t("voice.recorder.notInLibrary", { defaultValue: "This transcript is not in the Library yet." })} {job.notSaved}{" "}
                      <button type="button" className="link-button" onClick={() => void saveUnsavedTranscript(job.id)}>
                        {t("voice.saveToLibrary", { defaultValue: "Save to Library" })}
                      </button>
                    </span>
                  ) : null}
                  {job.status === "error" && job.error && ((job.error.actionLabel && job.error.action !== "retry") || job.error.details) ? (
                    <span className="voice-queue__error">
                      {job.error.actionLabel && job.error.action !== "retry" ? (
                        <button type="button" className="link-button" onClick={() => runErrorAction(job)}>
                          {job.error.actionLabel}
                        </button>
                      ) : null}
                      {job.error.details ? (
                        <details className="voice-error-details">
                          <summary>{t("voice.errors.detailsToggle", { defaultValue: "Details" })}</summary>
                          <span className="muted-text">{job.error.details}</span>
                        </details>
                      ) : null}
                    </span>
                  ) : null}
                </li>
              ))}
            </ul>
          ) : null}
          {jobs.some((job) => job.libraryId) ? (
            <div className="button-row">
              <button type="button" className="link-button" onClick={clearFinishedJobs}>
                {t("voice.recorder.clearFinished", { defaultValue: "Clear finished from this list" })}
              </button>
            </div>
          ) : null}
        </div>
      </Panel>

      <Panel
        title={open?.item.title ?? t("voice.editor.heading", { defaultValue: "Transcript" })}
        subtitle={
          open
            ? [open.item.durationS != null ? formatClock(open.item.durationS) : null, open.item.language, open.item.task === "translate" ? t("voice.editor.translated", { defaultValue: "translated to English" }) : null]
                .filter(Boolean)
                .join(" · ")
            : t("voice.editor.subtitle", { defaultValue: "Click a time or a word to play from there; double-click a line to edit it." })
        }
      >
        {open ? (
          <TranscriptEditor
            key={open.item.id}
            item={open.item}
            audioUrl={audioUrl}
            onSendToChat={onSendToChat}
          />
        ) : (
          <div className="empty-state">
            <p className="muted-text">{t("voice.editor.none", { defaultValue: "Finished transcripts open here and are kept in the Library." })}</p>
          </div>
        )}
      </Panel>
    </>
  );
}
