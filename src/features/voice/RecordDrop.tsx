import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { formatClock } from "./audio";
import type { Recorder } from "./recorder";
import { useVoiceStore } from "./voiceStore";

/** Record from the microphone, or drop or choose files: Transcribe and the sample of a cloned voice. */
export function RecordDrop({
  recorder, recordLabel, hint, chooseLabel, types, accept, inputLabel, multiple = false, maxSeconds, onFiles,
}: {
  recorder: Recorder;
  /** Name of the round button while nothing is recorded. */
  recordLabel: string;
  hint: string;
  chooseLabel: string;
  types?: string;
  accept: string;
  inputLabel?: string;
  multiple?: boolean;
  /** Shown beside the clock when a recording ends early by itself. */
  maxSeconds?: number;
  onFiles: (files: File[]) => void;
}) {
  const { t } = useTranslation("studio");
  const phase = useVoiceStore(recorder.store, (now) => now.phase);
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef<HTMLInputElement | null>(null);
  const waiting = t("voice.recorder.waiting", { defaultValue: "Waiting for the microphone…" });

  return (
    <div
      className={`voice-drop${dragging ? " voice-drop--active" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (e.dataTransfer.files.length > 0) onFiles(Array.from(e.dataTransfer.files));
      }}
    >
      <button
        type="button"
        className={`voice-record voice-record--${phase === "recording" ? "active" : phase}`}
        onClick={() => void (phase === "recording" ? recorder.stop() : recorder.start())}
        aria-label={phase === "recording" ? t("voice.stopRecording", { defaultValue: "Stop recording" }) : phase === "starting" ? waiting : recordLabel}
      >
        <span className="voice-record__dot" />
      </button>
      <div className="voice-drop__text">
        {phase === "recording" ? (
          <RecordMeter recorder={recorder} maxSeconds={maxSeconds} />
        ) : phase === "starting" ? (
          <span role="status">
            {waiting}{" "}
            <button type="button" className="link-button" onClick={recorder.cancel}>
              {t("voice.cancel", { defaultValue: "Cancel" })}
            </button>
          </span>
        ) : (
          <span>
            {hint}{" "}
            <button type="button" className="link-button" onClick={() => fileInput.current?.click()}>
              {chooseLabel}
            </button>{" "}
            {types ? <small className="muted-text voice-drop__types">{types}</small> : null}
          </span>
        )}
      </div>
      <input
        ref={fileInput}
        type="file"
        aria-label={inputLabel}
        accept={accept}
        multiple={multiple}
        hidden
        onChange={(e) => {
          const files = Array.from(e.target.files ?? []);
          e.target.value = "";
          if (files.length > 0) onFiles(files);
        }}
      />
    </div>
  );
}

function RecordMeter({ recorder, maxSeconds }: { recorder: Recorder; maxSeconds?: number }) {
  const { level, seconds } = useVoiceStore(recorder.store);
  return (
    <>
      <strong role="timer">
        {formatClock(seconds)}
        {maxSeconds ? ` / ${formatClock(maxSeconds)}` : ""}
      </strong>
      <span className="voice-level">
        <span className="voice-level__fill" style={{ transform: `scaleX(${0.05 + level * 0.95})` }} />
      </span>
    </>
  );
}
