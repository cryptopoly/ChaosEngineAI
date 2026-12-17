/**
 * A character's voice on the Cast step (B1489): the voice all their lines are spoken with, picked from the voice list
 * (the same picker as the film's voice), and "Hear it", which says their first line (or a hello) in that voice.
 * Automatic: a voice is picked for them when their lines are first spoken, never one another character has.
 */
import { useEffect } from "react";
import { useTranslation } from "react-i18next";
import { PlayIcon, StopIcon } from "../../../components/icons/ActionIcons";
import type { StoryboardProject, StoryboardReference } from "../../../types";
import { speechPlayer, useSpeechPlayer } from "../../voice/speechPlayer";
import type { UseStoryboardResult } from "../useStoryboard";
import { VoicePicker } from "../VoicePicker";
import { sampleLine } from "./voicesLogic";
import "./voices.css";

export interface CharacterVoiceProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  reference: StoryboardReference;
  name: string;
}

export function CharacterVoice({ story, project, reference, name }: CharacterVoiceProps) {
  const { t } = useTranslation("studio");
  const player = useSpeechPlayer();
  const owner = `cast-voice-${reference.id}`;
  const playing = player.ownerId === owner && player.status !== "idle";
  const voice = reference.voice ?? null;
  const hello = t("flow.cast.voice.hello", { defaultValue: "Hello, I am {name}.", name });

  useEffect(() => () => {
    if (speechPlayer.getState().ownerId === owner) speechPlayer.stop();
  }, [owner]);

  return (
    <div className="flow-voice" data-testid="character-voice">
      <VoicePicker
        value={voice}
        label={t("flow.cast.voice.label", { defaultValue: "Voice" })}
        automaticLabel={t("flow.cast.voice.automatic", { defaultValue: "Automatic: picked when the lines are spoken" })}
        allowTyped={false}
        onChange={(next) => void story.op("edit_reference", { refId: reference.id, voice: next ?? "" })}
      />
      <div className="flow-voice__row">
        <button
          type="button"
          className="secondary-button small-button"
          disabled={!voice}
          title={voice ? undefined : t("flow.cast.voice.pickFirst", { defaultValue: "Pick a voice first." })}
          aria-label={playing
            ? t("flow.cast.voice.stopOf", { defaultValue: "Stop {name}'s voice", name })
            : t("flow.cast.voice.hearOf", { defaultValue: "Hear {name}'s voice", name })}
          onClick={() => (playing ? speechPlayer.stop() : voice && void speechPlayer.play(owner, sampleLine(project, reference, hello), voice, 1))}
        >
          {playing ? <StopIcon aria-hidden="true" /> : <PlayIcon aria-hidden="true" />}
          {playing ? t("flow.cast.voice.stop", { defaultValue: "Stop" }) : t("flow.cast.voice.hear", { defaultValue: "Hear it" })}
        </button>
        <span className="muted-text">
          {voice
            ? t("flow.cast.voice.note", { defaultValue: "Every line {name} says uses this voice.", name })
            : t("flow.cast.voice.noteAutomatic", { defaultValue: "A voice is picked for {name} when the lines are spoken.", name })}
        </span>
      </div>
      {player.ownerId === owner && player.error ? <p className="callout error" role="alert">{player.error}</p> : null}
    </div>
  );
}
