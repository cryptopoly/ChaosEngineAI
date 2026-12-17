/**
 * A character's voice on the Cast step. D0260: first how they sound when a clip says their lines (a few words: age,
 * sex, accent, tone, pace; empty reads them from their look), saved when the field loses focus (`edit_reference`
 * field `voiceDescription`). Then (B1489) the voice their narrated or off-screen lines are spoken with, picked from the voice list
 * (the same picker as the film's voice), and "Hear it", which says their first line (or a hello) in that voice.
 * Automatic: a voice is picked for them when a line of theirs is first spoken by a voice, never one another character
 * has, and only one that fits their age and sex (bug N). When none here fits, a plain note says so (`noFit`), with
 * "Keep {name}'s lines in the clip" for lines moved to a voice that their clip can say. "Describe a voice" speaks from
 * the words above, so "Hear it" waits for the lines.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { PlayIcon, StopIcon } from "../../../components/icons/ActionIcons";
import type { StoryboardProject, StoryboardReference } from "../../../types";
import { speechPlayer, useSpeechPlayer } from "../../voice/speechPlayer";
import type { UseStoryboardResult } from "../useStoryboard";
import { VoicePicker } from "../VoicePicker";
import { Callout } from "../flow/style/FlowParts";
import type { VoiceNoFit } from "./voicesApi";
import { DESIGN_VOICE, linesBackToClip, sampleLine } from "./voicesLogic";
import "./voices.css";

export interface CharacterVoiceProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  reference: StoryboardReference;
  name: string;
  /** No voice here fits them (from the lines state, bug N); null when one does or they need none. */
  noFit?: VoiceNoFit | null;
}

export function CharacterVoice({ story, project, reference, name, noFit = null }: CharacterVoiceProps) {
  const { t } = useTranslation("studio");
  const player = useSpeechPlayer();
  const owner = `cast-voice-${reference.id}`;
  const playing = player.ownerId === owner && player.status !== "idle";
  const voice = reference.voice ?? null;
  const designed = voice === DESIGN_VOICE;
  const backToClip = noFit ? linesBackToClip(project, reference.id) : [];
  const designNote = t("flow.cast.voice.designNote", { defaultValue: "Lines {name} says off screen use a voice made from these words, heard once they are spoken.", name });
  const hello = t("flow.cast.voice.hello", { defaultValue: "Hello, I am {name}.", name });
  const savedWords = reference.voiceDescription ?? "";
  const [words, setWords] = useState(savedWords);
  useEffect(() => setWords(savedWords), [savedWords]);
  const saveWords = () => {
    const next = words.split(/\s+/).filter(Boolean).join(" ");
    if (next !== savedWords) void story.op("edit_reference", { refId: reference.id, voiceDescription: next });
  };

  useEffect(() => () => {
    if (speechPlayer.getState().ownerId === owner) speechPlayer.stop();
  }, [owner]);

  return (
    <div className="flow-voice" data-testid="character-voice">
      <label className="flow-voice__words">
        <span>{t("flow.cast.voice.wordsLabel", { defaultValue: "How {name} sounds in the clips", name })}</span>
        <input
          className="text-input"
          value={words}
          maxLength={200}
          placeholder={t("flow.cast.voice.wordsAutomatic", { defaultValue: "Automatic: read from the look, for example an elderly woman's voice, soft, slow" })}
          onChange={(event) => setWords(event.target.value)}
          onBlur={saveWords}
          onKeyDown={(event) => event.key === "Enter" && saveWords()}
        />
        <span className="muted-text">
          {t("flow.cast.voice.wordsNote", { defaultValue: "When {name} is in the picture, the clip says their lines in this voice: age, accent, tone and pace.", name })}
        </span>
      </label>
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
          disabled={!voice || designed}
          title={designed ? designNote : voice ? undefined : t("flow.cast.voice.pickFirst", { defaultValue: "Pick a voice first." })}
          aria-label={playing
            ? t("flow.cast.voice.stopOf", { defaultValue: "Stop {name}'s voice", name })
            : t("flow.cast.voice.hearOf", { defaultValue: "Hear {name}'s voice", name })}
          onClick={() => (playing ? speechPlayer.stop() : voice && void speechPlayer.play(owner, sampleLine(project, reference, hello), voice, 1))}
        >
          {playing ? <StopIcon aria-hidden="true" /> : <PlayIcon aria-hidden="true" />}
          {playing ? t("flow.cast.voice.stop", { defaultValue: "Stop" }) : t("flow.cast.voice.hear", { defaultValue: "Hear it" })}
        </button>
        <span className="muted-text">
          {designed
            ? designNote
            : voice
              ? t("flow.cast.voice.noteOffScreen", { defaultValue: "Lines {name} says off screen use this voice.", name })
              : t("flow.cast.voice.noteAutomatic", { defaultValue: "A voice is picked for {name} when the lines are spoken.", name })}
        </span>
      </div>
      {noFit && !voice ? (
        <div data-testid="voice-no-fit">
          <Callout tone="warn">
            {t("flow.cast.voice.noFit", {
              defaultValue: "No voice here sounds like {name} ({age, select, old {an older } other {a }}{sex, select, female {woman} male {man} other {person}}), so lines {name} says off screen or with a voice stay silent. Pick a voice above, or add a model that makes a voice from words under Voice > Models.",
              name, age: noFit.age ?? "any", sex: noFit.gender ?? "any",
            })}
          </Callout>
          {backToClip.length ? (
            <button type="button" className="secondary-button small-button"
              onClick={() => void (async () => {
                for (const item of backToClip) await story.op("line_voice", { ...item, useVoice: false });
              })()}>
              {t("flow.cast.voice.keepInClip", { defaultValue: "Keep {name}'s lines in the clip", name })}
            </button>
          ) : null}
        </div>
      ) : null}
      {player.ownerId === owner && player.error ? <p className="callout error" role="alert">{player.error}</p> : null}
    </div>
  );
}
