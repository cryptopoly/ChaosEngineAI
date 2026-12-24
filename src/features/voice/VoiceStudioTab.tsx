import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Disclosure } from "../../components/Disclosure";
import { PageHeaderActions } from "../../components/PageHeaderActions";
import { Panel } from "../../components/Panel";
import { StudioShell } from "../../components/StudioShell";
import type { TabId, VoiceRuntime } from "../../types";
import { SpeakScreen } from "./speak/SpeakScreen";
import { VoicesScreen } from "./speak/VoicesScreen";
import { DESIGN_VOICE_ID, defaultVoice } from "./speak/speakLogic";
import { useVoiceCatalog, type VoiceCatalog } from "./speak/useVoiceCatalog";
import { useVoice } from "./VoiceContext";
import { endRecordingOutOfSight } from "./audio";
import { VoiceSetupCard, laneDescription, setupHasMissing } from "./setup/VoiceSetupCard";
import { useVoicePackJob } from "./setup/voicePackJob";
import { TranscribePanel, type OpenRequest as TranscriptRequest } from "./studio/TranscribePanel";
import { STUDIO_MODES, readStudioMode, requestedMode, writeStudioMode, type StudioTask, type VoiceStudioRequest } from "./voiceStudioMode";
import "./voiceStudio.css";

export { pickDefaultSttModel } from "./studio/TranscribePanel";
/** What another tab asks the Studio to open: a transcript, a mode, a voice on Speak. */
export type OpenRequest = VoiceStudioRequest;

export interface VoiceStudioTabProps {
  voiceRuntime: VoiceRuntime | null;
  backendOnline: boolean;
  /** A Library transcript to open, or a mode and voice to show (Models > Use in Speak). */
  openRequest: OpenRequest | null;
  onSendToChat: (text: string) => void;
  onTabChange: (tab: TabId) => void;
}

// A request is acted on once, not again each time the Studio is opened while it is still the latest one.
let handledNonce = 0;

/**
 * Voice setup in place on the Studio (voice studio UX audit, changes 1 and 10; UX declutter phase 4): the whole
 * page before the first install, and a full panel under the mode tabs while an install runs and after one fails.
 * Once installed it folds: to one line under the tabs that says something is still missing, or, when everything
 * this computer can do is ready, to one chip beside the tabs. Either opens the setup card in place.
 */
export function StudioSetup({
  runtime,
  catalog,
  onOpenChat,
  onOpenClone,
}: {
  runtime: VoiceRuntime;
  catalog: VoiceCatalog;
  onOpenChat: () => void;
  onOpenClone: () => void;
}) {
  const { t } = useTranslation("studio");
  const { refresh } = useVoice();
  const refreshModels = catalog.refresh;
  const onInstallDone = useCallback(() => {
    refresh();
    void refreshModels();
  }, [refresh, refreshModels]);
  const pack = useVoicePackJob(runtime, onInstallDone);
  const missing = setupHasMissing(runtime, catalog);
  const title = t("voice.setup.title", { defaultValue: "Voice setup" });
  const card = (
    <VoiceSetupCard
      runtime={runtime}
      pack={pack}
      catalog={catalog}
      onRuntimeChanged={refresh}
      onOpenChat={onOpenChat}
      onOpenClone={runtime.installed ? onOpenClone : undefined}
    />
  );
  // A failed install stays open so its error and Repair are in view.
  const failed = pack.job.phase === "error" || pack.error != null;
  if (!runtime.installed || pack.job.running || failed) {
    return (
      <Panel
        title={title}
        subtitle={t("voice.setup.studioSubtitle", {
          defaultValue: "{lane}. Everything runs on this computer; nothing is sent online.",
          lane: laneDescription(runtime),
        })}
        className="span-2 voice-setup-panel"
      >
        {card}
      </Panel>
    );
  }
  // Installed: one line, so Generate stays in view; a missing part is named there and installed from the open card.
  if (missing) {
    return (
      <div className="span-2 voice-setup-panel voice-setup-panel--line">
        <Disclosure id="voice-setup-missing" title={t("voice.setup.someMissing", { defaultValue: "Voice setup: some tasks still need a download. Open to install them" })}>
          {card}
        </Disclosure>
      </div>
    );
  }
  // Everything ready: one chip; its title keeps the full sentence.
  return (
    <details className="span-2 voice-setup-panel voice-setup-panel--ready">
      <summary className="voice-setup-chip" title={t("voice.setup.allReady", { defaultValue: "Voice setup: everything this computer can do is ready" })}>
        <span className="voice-setup-chip__mark" aria-hidden="true">
          ✓
        </span>
        {t("voice.setup.readyChip", { defaultValue: "Voice setup ready" })}
      </summary>
      {card}
    </details>
  );
}

export function VoiceStudioTab({ voiceRuntime, backendOnline, openRequest, onSendToChat, onTabChange }: VoiceStudioTabProps) {
  const { t, i18n } = useTranslation("studio");
  const [mode, setModeState] = useState<StudioTask>(readStudioMode);
  const { settings, saveSettings } = useVoice();
  const catalog = useVoiceCatalog(backendOnline, voiceRuntime?.lane);
  const [voiceId, setVoiceId] = useState("");
  const [speakText, setSpeakText] = useState<{ text: string; nonce: number } | null>(null);
  // Until the person picks a voice, Speak follows the default rule, so a natural voice that finishes downloading
  // becomes the starting voice; a chosen voice that disappears (a deleted clone) falls back to the rule too.
  const picked = useRef(false);
  const speakVoice = settings.speakVoice ?? "";

  const setMode = (next: StudioTask) => {
    // The other two stay mounted but out of sight: a recording there ends and is kept (SND-01).
    if (next !== mode) endRecordingOutOfSight();
    setModeState(next);
    writeStudioMode(next);
  };

  useEffect(() => {
    if (!catalog.loaded) return;
    if (picked.current && catalog.voices.some((v) => v.id === voiceId)) return;
    picked.current = false; // a voice made just now is not in the list yet: the saved choice is taken when it comes
    const next = defaultVoice(catalog.voices, speakVoice, i18n.language);
    if (next && next !== voiceId) setVoiceId(next);
  }, [catalog.loaded, catalog.voices, voiceId, speakVoice, i18n.language]);

  /** The person chose a voice: it becomes the Speak voice next time too (the chat voice is not touched). */
  const pickVoice = (id: string) => {
    picked.current = true;
    setVoiceId(id);
    if (id !== speakVoice) void saveSettings({ speakVoice: id });
  };

  const useVoiceInSpeak = (id: string) => {
    pickVoice(id);
    setMode("speak");
  };

  // The transcript part of a request goes to the Transcribe editor; the mode and voice are handled here.
  const transcriptRequest = useMemo<TranscriptRequest | null>(
    () => (openRequest?.id ? { id: openRequest.id, nonce: openRequest.nonce } : null),
    [openRequest],
  );

  useEffect(() => {
    if (!openRequest || openRequest.nonce === handledNonce) return;
    handledNonce = openRequest.nonce;
    const wanted = requestedMode(openRequest);
    if (wanted) setMode(wanted);
    if (openRequest.voice) pickVoice(openRequest.voice);
    if (openRequest.text != null) setSpeakText({ text: openRequest.text, nonce: openRequest.nonce });
    // pickVoice and setMode only set state; the request is what matters here.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [openRequest]);

  const title = t("voice.studio.title", { defaultValue: "Voice Studio" });
  // The same shortcuts as the other Studios: Models, then where the results are kept.
  const headerActions = (
    <PageHeaderActions>
      <button type="button" className="secondary-button" onClick={() => onTabChange("voice-models")}>
        {t("studioKit.models", { defaultValue: "Models" })}
      </button>
      <button type="button" className="secondary-button" onClick={() => onTabChange("voice-gallery")}>
        {t("voice.studio.library", { defaultValue: "Library" })}
      </button>
    </PageHeaderActions>
  );

  if (!backendOnline || !voiceRuntime) {
    return (
      <div className="content-grid discover-page voice-page">
        {headerActions}
        <Panel className="span-2">
          <div className="empty-state">
            <p className="muted-text">{t("voice.offline", { defaultValue: "Waiting for the backend…" })}</p>
          </div>
        </Panel>
      </div>
    );
  }

  const setup = (
    <StudioSetup runtime={voiceRuntime} catalog={catalog} onOpenChat={() => onTabChange("chat")} onOpenClone={() => setMode("clone")} />
  );
  const installed = voiceRuntime.installed;

  // Voice always lands here (change 10): before the first install the setup card is the page. The setup sits in the
  // same place in both trees (second in the header, after the mode tabs once installed), so the card and a model
  // download queued behind the install stay mounted when the install finishes.
  const header = (
    <>
      {installed ? (
        <div className="segmented voice-studio__modes" role="tablist" aria-label={title}>
          {STUDIO_MODES.map((value) => (
            <button
              key={value}
              type="button"
              role="tab"
              aria-selected={mode === value}
              className={mode === value ? "segment active" : "segment"}
              onClick={() => setMode(value)}
            >
              {value === "transcribe"
                ? t("voice.transcribe.title", { defaultValue: "Transcribe" })
                : value === "speak"
                  ? t("voice.speak.title", { defaultValue: "Speak" })
                  : t("voice.studio.voicesTask", { defaultValue: "Voices" })}
            </button>
          ))}
        </div>
      ) : null}
      {setup}
    </>
  );

  // All three stay mounted so a running queue or generation survives a switch. The Voices tab lists every voice, with
  // New cloned voice and Design a voice.
  const panes = installed ? (
    <>
      <div className={`voice-studio__pane${mode === "transcribe" ? "" : " voice-studio__pane--hidden"}`}>
        <TranscribePanel
          runtime={voiceRuntime}
          openRequest={transcriptRequest}
          onSendToChat={onSendToChat}
          onOpenModels={() => onTabChange("voice-models")}
        />
      </div>
      <div className={`voice-studio__pane${mode === "speak" ? "" : " voice-studio__pane--hidden"}`}>
        <SpeakScreen
          catalog={catalog}
          voiceId={voiceId}
          onVoiceChange={pickVoice}
          onTabChange={onTabChange}
          onNewClone={() => setMode("clone")}
          textRequest={speakText}
        />
      </div>
      <div className={`voice-studio__pane${mode === "clone" ? "" : " voice-studio__pane--hidden"}`}>
        <VoicesScreen
          catalog={catalog}
          speakVoiceId={voiceId}
          onUseInSpeak={pickVoice}
          onSpeakWith={useVoiceInSpeak}
          onDesign={() => useVoiceInSpeak(DESIGN_VOICE_ID)}
          onGetMore={() => onTabChange("voice-models")}
        />
      </div>
    </>
  ) : null;

  return (
    <div className="content-grid discover-page voice-page voice-studio-page">
      {headerActions}
      <div className="span-2 voice-studio__shell">
        <StudioShell studioId="voice-studio" header={header} inputs={panes} />
      </div>
    </div>
  );
}
