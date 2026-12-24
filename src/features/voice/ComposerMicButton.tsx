import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { MicSettingsButton } from "./MicSettingsButton";
import { formatClock, micErrorMessage } from "./audio";
import { dismissDictation, retryDictation, transcribeDictation, useDictation } from "./dictation";
import { useRecorder, type Recorder } from "./recorder";
import { useVoice } from "./VoiceContext";
import { useVoiceStore } from "./voiceStore";

/** Hold longer than this and releasing the button stops (push-to-talk). */
const HOLD_MS = 350;

export interface ComposerMicButtonProps {
  /** The chat this composer writes to, null while none is open. Without it no dictation is sent by itself. */
  chatId?: string | null;
  /** Text to add to the composer. */
  onTranscript: (text: string) => void;
  /** Called after onTranscript when the user enabled auto-send. */
  onAutoSend?: () => void;
  disabled?: boolean;
}

function MicMeter({ recorder }: { recorder: Recorder }) {
  const { level, seconds } = useVoiceStore(recorder.store);
  return (
    <span className="composer-mic__meter">
      <span className="composer-mic__bar" style={{ transform: `scaleX(${0.1 + level * 0.9})` }} />
      <span className="composer-mic__time" role="timer">{formatClock(seconds)}</span>
    </span>
  );
}

/**
 * Dictation into a composer. Click to start and click to stop, or hold and
 * release (push-to-talk). Ctrl/Cmd+Shift+M toggles from the keyboard.
 */
export function ComposerMicButton({ chatId, onTranscript, onAutoSend, disabled = false }: ComposerMicButtonProps) {
  const { t } = useTranslation("chat");
  const { runtime, settings, platform, openVoiceModels } = useVoice();
  const [note, setNote] = useState<string | null>(null);
  const pressedAtRef = useRef(0);
  const installed = Boolean(runtime?.sttAvailable);
  const engine = { model: settings.sttModel || undefined, language: settings.language || undefined };

  const dictation = useDictation({
    chatId,
    onTranscript,
    onAutoSend: () => {
      if (settings.autoSend) onAutoSend?.();
    },
  });
  const recorder = useRecorder({
    onRecording: (recording) => void transcribeDictation(recording, engine),
    onError: (err) => setNote(micErrorMessage(err, platform)),
  });
  const phase = useVoiceStore(recorder.store, (now) => now.phase);
  const state = dictation.phase === "transcribing" ? "transcribing" : phase;
  // A chat that is answering takes no new dictation, but one that runs can always be ended.
  const blocked = state === "transcribing" || (disabled && state === "idle");

  const toggle = () => {
    if (blocked) return;
    if (!installed) {
      openVoiceModels();
    } else if (state === "idle") {
      setNote(null);
      void recorder.start(chatId);
    } else if (state === "recording") {
      void recorder.stop();
    }
  };

  const keys = useRef({ toggle, cancel: recorder.cancel });
  keys.current = { toggle, cancel: recorder.cancel };
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.shiftKey && event.key.toLowerCase() === "m") {
        event.preventDefault();
        if (!event.repeat) keys.current.toggle();
      }
      // An Escape that closed a menu or a dialog has done its work.
      if (event.key === "Escape" && !event.defaultPrevented) keys.current.cancel();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const title = !installed
    ? t("voice.installToDictate", { defaultValue: "Voice input needs the voice runtime. Click to install it." })
    : state === "recording"
      ? t("voice.stopDictation", { defaultValue: "Stop and transcribe (Esc cancels)" })
      : state === "transcribing"
        ? t("voice.transcribing", { defaultValue: "Transcribing…" })
        : state === "starting"
          ? t("dictation.waitingForMic", { defaultValue: "Waiting for the microphone…" })
          : t("voice.startDictation", { defaultValue: "Dictate (click, or hold to talk; Ctrl/Cmd+Shift+M)" });

  const heardNothing = dictation.heardNothing
    ? t("voice.heardNothing", { defaultValue: "No speech was heard. Try again closer to the microphone." })
    : null;
  const line = note ?? heardNothing;
  const failed = dictation.error;

  return (
    <div className={`composer-mic${failed && state === "idle" ? " composer-mic--kept" : ""}`}>
      {state === "starting" ? (
        <span className="composer-mic__waiting" role="status">
          {title}
          <button type="button" className="link-button" onClick={recorder.cancel}>
            {t("dictation.cancel", { defaultValue: "Cancel" })}
          </button>
        </span>
      ) : null}
      {state === "recording" ? (
        <MicMeter recorder={recorder} />
      ) : null}
      {failed && state === "idle" ? (
        <div className="composer-mic__kept" role="alert">
          <p title={failed.details || undefined}>
            {failed.sentence} {t("dictation.kept", { defaultValue: "Your recording is kept." })}
          </p>
          <span>
            {failed.actionLabel && failed.action !== "retry" ? (
              <button type="button" className="secondary-button" onClick={openVoiceModels}>{failed.actionLabel}</button>
            ) : null}
            <button type="button" className="secondary-button" onClick={() => void retryDictation(engine)}>
              {t("dictation.tryAgain", { defaultValue: "Try again" })}
            </button>
            <button type="button" className="secondary-button" onClick={dismissDictation}>
              {t("dictation.discard", { defaultValue: "Discard" })}
            </button>
          </span>
        </div>
      ) : null}
      <button
        type="button"
        className={`composer-mic__button composer-mic__button--${state}${installed ? "" : " composer-mic__button--off"}`}
        title={title}
        aria-label={title}
        aria-pressed={state === "recording"}
        disabled={blocked}
        onPointerDown={(event) => {
          if (event.button !== 0) return;
          // Letting go beside the button counts too.
          event.currentTarget.setPointerCapture(event.pointerId);
          pressedAtRef.current = Date.now();
          toggle();
        }}
        onPointerUp={() => {
          if (Date.now() - pressedAtRef.current < HOLD_MS) return;
          if (state === "starting") {
            setNote(t("dictation.letGoEarly", { defaultValue: "The microphone was not on yet. Click once, or hold the button until the clock runs." }));
          }
          void recorder.stop();
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            if (!event.repeat) toggle();
          }
        }}
      >
        {state === "transcribing" ? (
          <span className="composer-mic__spinner" aria-hidden="true" />
        ) : (
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <rect x="9" y="2" width="6" height="12" rx="3" />
            <path d="M5 10a7 7 0 0 0 14 0" />
            <line x1="12" y1="17" x2="12" y2="22" />
          </svg>
        )}
      </button>
      {line && state === "idle" ? (
        <span
          className="composer-mic__error"
          role="alert"
          title={line}
          onClick={() => {
            setNote(null);
            if (!failed) dismissDictation();
          }}
        >
          {line}
        </span>
      ) : null}
      <MicSettingsButton error={note} platform={platform} />
    </div>
  );
}
