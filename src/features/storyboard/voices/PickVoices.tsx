/**
 * The Cast step's "Pick voices for me" (B1489): a voice for every character with none, never two the same while
 * enough are ready, matched to what the words say about them where the voices tell (`cast_voices.pick`). Applied as
 * one `set_voices` op (one Undo). Also says when two characters share a voice.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardProject } from "../../../types";
import { Callout } from "../flow/style/FlowParts";
import type { UseStoryboardResult } from "../useStoryboard";
import { suggestVoices } from "./voicesApi";
import { sharedVoices } from "./voicesLogic";

export function PickVoices({ story, project }: { story: UseStoryboardResult; project: StoryboardProject }) {
  const { t } = useTranslation("studio");
  const [note, setNote] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  const [busy, setBusy] = useState(false);
  const shared = sharedVoices(project);
  const without = project.references.characters.filter((r) => !r.voice && (r.name.trim() || r.description.trim())).length;
  if (project.references.characters.length === 0) return null;

  async function pick() {
    setBusy(true);
    setNote(null);
    setFailed(false);
    try {
      const answer = await suggestVoices(project.id);
      if (Object.keys(answer.voices).length) await story.op("set_voices", { voices: answer.voices });
      else setNote(answer.speech ?? t("flow.cast.voice.allSet", { defaultValue: "Every character has a voice." }));
    } catch {
      // A plain sentence, never the backend's own text (polish review M7); the button is the retry.
      setFailed(true);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <button type="button" className="secondary-button" disabled={busy || without === 0} onClick={() => void pick()}
        title={without === 0 ? t("flow.cast.voice.allSet", { defaultValue: "Every character has a voice." }) : undefined}>
        {t("flow.cast.voice.pick", { defaultValue: "Pick voices for me" })}
      </button>
      {note ? <span className="muted-text" role="status">{note}</span> : null}
      {failed ? (
        <Callout tone="error">
          {t("flow.cast.voice.pickFailed", { defaultValue: "The voices could not be picked. Try Pick voices for me again." })}
        </Callout>
      ) : null}
      {shared.map((names) => (
        <span key={names.join("|")} className="muted-text" role="note">
          {t("flow.cast.voice.shared", { defaultValue: "{names} share one voice.", names: names.join(", ") })}
        </span>
      ))}
    </>
  );
}
