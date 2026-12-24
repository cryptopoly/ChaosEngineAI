import { useEffect, useRef, useState } from "react";
import { CloneStatement } from "./CloneStatement";
import { useTranslation } from "react-i18next";
import { MicSettingsButton } from "../MicSettingsButton";
import { RecordDrop } from "../RecordDrop";
import { formatClock, micErrorMessage } from "../audio";
import { useRecorder } from "../recorder";
import { useVoice } from "../VoiceContext";
import { describeVoiceError } from "../voiceErrorText";
import { useVoiceStore } from "../voiceStore";
import { CloneModelPicker } from "./CloneModelPicker";
import { downloadCloneModel, getCloneModels, type CloneModel } from "./cloneApi";
import {
  MAX_SAMPLE_S,
  SAMPLE_EXTENSIONS,
  cloneErrorFix,
  isSampleFile,
  missingForVoice,
  pickCloneModel,
  sampleLengthProblem,
  type MissingForVoice,
  type NewVoiceDetails,
} from "./cloneLogic";
import { changeNewVoice, newVoiceDraft, saveNewVoice, setSample } from "./newVoiceDraft";
import { VoiceErrorNotice } from "./VoiceErrorNotice";

type StepName = "permission" | "sample" | "name" | "model";

/**
 * Making a cloned voice, in four numbered steps: 1 Permission (whose voice it is and the one tick), 2 Sample (a file
 * from this computer or a microphone recording), 3 Name, 4 Model. The backend checks the sample's type and length
 * and stores the speaker's name, the basis and the time with the voice. A failure shows one sentence and at most one
 * button (``describeVoiceError``), with the raw text under Details.
 */
export function NewVoiceForm({
  onOpenSetup,
}: {
  /** The fix for a missing runtime, add-on or ffmpeg; Voice Models when not given. */
  onOpenSetup?: () => void;
}) {
  const { t } = useTranslation("studio");
  const { platform, openVoiceModels } = useVoice();
  const { details, sampleText, file, recording, model: chosenModel, saving, error } = useVoiceStore(newVoiceDraft);
  // Only a blocked microphone has its own button (open the system settings); it reads the raw text.
  const [micError, setMicError] = useState<string | null>(null);
  const stepRefs = useRef<Partial<Record<StepName, HTMLElement | null>>>({});
  const [models, setModels] = useState<CloneModel[]>([]);

  const refreshModels = async () => {
    try {
      setModels((await getCloneModels()).models);
    } catch {
      // The picker then shows the download prompt; saving stays off until a model is known.
    }
  };
  useEffect(() => {
    void refreshModels();
  }, []);
  // A download in progress: look again until it finishes.
  const fetching = models.some((m) => m.download.state === "downloading");
  useEffect(() => {
    if (!fetching) return;
    const timer = window.setInterval(() => void refreshModels(), 3000);
    return () => window.clearInterval(timer);
  }, [fetching]);
  // The choice, or the default while the person has not changed it (or the chosen model is gone).
  const preselected = pickCloneModel(models);
  const modelKey = models.some((m) => m.key === chosenModel && m.installed && m.supported) ? chosenModel : (preselected?.key ?? "");

  const set = (patch: Partial<NewVoiceDetails>) => changeNewVoice({ details: { ...details, ...patch } });
  const stepTitle = (n: number, label: string) => t("voice.clone.stepTitle", { defaultValue: "{n}. {label}", n, label });

  const chooseFile = (next: File | null) => {
    setMicError(null);
    setSample(next);
  };

  const recorder = useRecorder({
    maxSeconds: MAX_SAMPLE_S,
    onRecording: ({ blob, seconds, end }) => {
      // A recording cut off by leaving, too short to use, does not replace the sample that was there.
      if (end !== "left" || sampleLengthProblem(seconds) === null) setSample(null, { blob, seconds });
    },
    onError: (err) => {
      const message = micErrorMessage(err, platform);
      setMicError(message);
      changeNewVoice({ error: describeVoiceError(message) });
    },
  });
  const recordingNow = useVoiceStore(recorder.store, (now) => now.phase !== "idle");

  const fileTypeProblem = file !== null && !isSampleFile(file.name);
  const lengthProblem = file ? null : sampleLengthProblem(recording?.seconds ?? null);
  const hasSample = (file !== null && !fileTypeProblem) || (recording !== null && lengthProblem === null);

  const missing = missingForVoice(details, hasSample, modelKey);
  const missingText: Record<MissingForVoice, string> = {
    basis: t("voice.cloneForm.missingBasis", { defaultValue: "whose voice it is" }),
    confirm: t("voice.cloneForm.missingConfirm", { defaultValue: "the tick under Permission" }),
    sample: t("voice.cloneForm.missingSample", { defaultValue: "a sample of 3 to 30 seconds" }),
    name: t("voice.cloneForm.missingName", { defaultValue: "the speaker's name" }),
    model: t("voice.cloneForm.missingModel", { defaultValue: "a cloning model" }),
  };

  const goTo = (step: StepName) => stepRefs.current[step]?.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
  // The one button of an error: what this form can do for its action; none for the others (the sentence stands alone).
  const errorAction = (() => {
    // The model that hears the sample's words is not one of the cloning models below.
    if (error?.code === "stt_model_missing") return openVoiceModels;
    const fix = error ? cloneErrorFix(error.action) : null;
    switch (fix) {
      case "retry":
        return () => void saveNewVoice(modelKey);
      case "sample":
        return () => {
          chooseFile(null);
          goTo("sample");
        };
      case "permission":
        return () => goTo("permission");
      case "model":
        return () => goTo("model");
      case "setup":
        return onOpenSetup ?? openVoiceModels;
      default:
        return null;
    }
  })();

  const section = (step: StepName) => (node: HTMLElement | null) => {
    stepRefs.current[step] = node;
  };

  return (
    <div className="voice-studio voice-clone__new">
      <CloneStatement />
      <fieldset className="voice-clone__basis voice-clone__step" ref={section("permission")}>
        <legend>{stepTitle(1, t("voice.clone.stepPermission", { defaultValue: "Permission" }))}</legend>
        <p className="muted-text">{t("voice.clone.whose", { defaultValue: "Whose voice is it?" })}</p>
        <label>
          <input type="radio" name="clone-basis" checked={details.basis === "own"} onChange={() => set({ basis: "own" })} />{" "}
          {t("voice.clone.basisOwn", { defaultValue: "My own voice" })}
        </label>
        <label>
          <input type="radio" name="clone-basis" checked={details.basis === "permission"} onChange={() => set({ basis: "permission" })} />{" "}
          {t("voice.clone.basisPermission", { defaultValue: "Someone who gave me permission" })}
        </label>
        <label className="voice-clone__confirm">
          <input type="checkbox" checked={details.confirmed} onChange={(e) => set({ confirmed: e.target.checked })} />{" "}
          {t("voice.clone.confirm", { defaultValue: "This is my own voice, or the speaker has given me permission to clone it." })}
        </label>
      </fieldset>
      <div className="voice-clone__sample voice-clone__step" ref={section("sample")}>
        <h4>{stepTitle(2, t("voice.clone.stepSample", { defaultValue: "Sample" }))}</h4>
        <p className="muted-text">
          {t("voice.clone.sampleHelp", {
            defaultValue:
              "3 to 30 seconds of the same person speaking clearly. Upload a WAV, MP3, M4A, FLAC or OGG file, or record with the microphone. 10 to 20 seconds works best.",
          })}
        </p>
        <p className="muted-text">
          {t("voice.clone.sampleMinimumTurbo", {
            defaultValue: "Chatterbox-Turbo needs at least 5 seconds. A sample of 10 seconds or more works with every cloning model.",
          })}
        </p>
        <RecordDrop
          recorder={recorder}
          recordLabel={recording ? t("voice.clone.recordAgain", { defaultValue: "Record again" }) : t("voice.record", { defaultValue: "Record" })}
          hint={
            recording
              ? t("voice.cloneForm.recordAgainHint", { defaultValue: "Record again, or use a file instead." })
              : t("voice.cloneForm.recordHint", { defaultValue: "Record, or drop a file here. A recording ends by itself at 30 seconds." })
          }
          chooseLabel={t("voice.cloneForm.chooseFile", { defaultValue: "Choose a file" })}
          accept={SAMPLE_EXTENSIONS.join(",")}
          inputLabel={t("voice.clone.sampleFile", { defaultValue: "Voice sample file" })}
          maxSeconds={MAX_SAMPLE_S}
          onFiles={([next]) => {
            // A drop does not throw away the recording that is being made.
            if (!recordingNow) chooseFile(next);
          }}
        />
        {file || recording ? (
          <div className="button-row voice-clone__chosen">
            {recording ? (
              <>
                <audio controls src={recording.url} aria-label={t("voice.clone.recordingPlayback", { defaultValue: "Your recording" })} />
                <span className="muted-text">{formatClock(recording.seconds)}</span>
              </>
            ) : (
              <span className="voice-clone__file">{file?.name}</span>
            )}
            <button type="button" className="link-button" disabled={saving} onClick={() => chooseFile(null)}>
              {t("voice.cloneForm.removeSample", { defaultValue: "Remove" })}
            </button>
          </div>
        ) : null}
        <label className="voice-settings__field">
          <span>{t("voice.clone.sampleText", { defaultValue: "Words spoken in the sample (optional; filled in automatically)" })}</span>
          <input className="text-input" maxLength={2000} value={sampleText} onChange={(e) => changeNewVoice({ sampleText: e.target.value })} />
        </label>
        {fileTypeProblem ? (
          <p className="voice-error" role="alert">
            {t("voice.clone.sampleType", { defaultValue: "Choose a WAV, MP3, M4A, FLAC or OGG file." })}
          </p>
        ) : null}
        {lengthProblem ? (
          <p className="voice-error" role="alert">
            {lengthProblem === "short"
              ? t("voice.clone.tooShort", { defaultValue: "The recording is shorter than 3 seconds. Record a little more." })
              : t("voice.clone.tooLong", { defaultValue: "The recording is longer than 30 seconds. Record a shorter sample." })}
          </p>
        ) : null}
      </div>
      <div className="voice-clone__name voice-clone__step" ref={section("name")}>
        <h4>{stepTitle(3, t("voice.clone.stepName", { defaultValue: "Name" }))}</h4>
        <div className="voice-studio__row">
          <label className="voice-settings__field">
            <span>{t("voice.clone.speakerName", { defaultValue: "Speaker's name" })}</span>
            <input className="text-input" maxLength={60} value={details.speakerName} onChange={(e) => set({ speakerName: e.target.value })} />
          </label>
          <label className="voice-settings__field">
            <span>{t("voice.clone.voiceName", { defaultValue: "Name for this voice (optional)" })}</span>
            <input className="text-input" maxLength={80} value={details.voiceName} onChange={(e) => set({ voiceName: e.target.value })} />
          </label>
        </div>
      </div>
      <div className="voice-clone__step" ref={section("model")}>
        <CloneModelPicker
          title={stepTitle(4, t("voice.clone.stepModel", { defaultValue: "Model" }))}
          models={models}
          selected={modelKey}
          onSelect={(model) => changeNewVoice({ model })}
          onDownload={(key) =>
            void downloadCloneModel(key).then(refreshModels, (err: unknown) => {
              setMicError(null);
              changeNewVoice({ error: describeVoiceError(err) });
              return refreshModels();
            })
          }
        />
      </div>
      <div className="button-row voice-clone__save">
        <button
          type="button"
          className="primary-button"
          disabled={missing.length > 0 || recordingNow || saving}
          onClick={() => {
            setMicError(null);
            void saveNewVoice(modelKey);
          }}
        >
          {saving ? t("voice.clone.saving", { defaultValue: "Saving the voice…" }) : t("voice.clone.save", { defaultValue: "Save voice" })}
        </button>
        {missing.length > 0 ? (
          <span className="muted-text">
            {t("voice.cloneForm.missing", {
              defaultValue: "Still missing: {things}.",
              things: missing.map((what) => missingText[what]).join(", "),
            })}
          </span>
        ) : null}
      </div>
      {error ? <VoiceErrorNotice view={error} onAction={errorAction} /> : null}
      <MicSettingsButton error={micError} platform={platform} />
    </div>
  );
}
