/**
 * Step 3, Cast (WP3): the characters, decided before the shots are written. "Suggest characters from the brief"
 * (the writer's names and looks, added in one Undo), "Add a character", then per character its name and look
 * ("Describe this character"), 4 or more pictures made with the picked style picture as a reference, and one picked.
 * Places, optional, sit below with the same cards. A film without characters may go on without.
 */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardReference } from "../../../types";
import { IN_EVERY_SHOT } from "../../../types/storyboard";
import { isEmptyReference, startsInEveryShot } from "../castLock";
import { castOutOfShots } from "./shots/shotsLogic";
import { ReferenceImagePicker } from "../ReferenceImagePicker";
import { RefCard } from "./cast/RefCard";
import type { FlowStepProps } from "./stepProps";
import { suggestCharacters } from "./style/candidatesApi";
import { PlusIcon } from "../../../components/icons/ActionIcons";
import { UserIcon } from "./style/FlowIcons";
import { Callout, WriterButton } from "./style/FlowParts";
import { roomFor } from "./style/flowRefsLogic";
import { useWriter, useWriterOff } from "./style/useWriter";
import "./style/flowRefs.css";
import { PickVoices } from "../voices/PickVoices";
import { getLinesState, type VoiceNoFit } from "../voices/voicesApi";

/** Bug N: the characters no voice here fits, read again whenever the project changes (a line moved, a voice set). */
function useVoiceNoFit(projectId: string, revision: number): Record<string, VoiceNoFit> {
  const [noFit, setNoFit] = useState<Record<string, VoiceNoFit>>({});
  useEffect(() => {
    let live = true;
    getLinesState(projectId)
      .then((state) => live && setNoFit(Object.fromEntries((state.noFit ?? []).map((item) => [item.refId, item]))))
      .catch(() => live && setNoFit({}));
    return () => {
      live = false;
    };
  }, [projectId, revision]);
  return noFit;
}

export function CastStep({ story, project, deps }: FlowStepProps) {
  const { t } = useTranslation("studio");
  const writer = useWriter();
  const noWriter = useWriterOff(project.id, deps.chat);
  const [ownFor, setOwnFor] = useState<StoryboardReference | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const { characters, places } = project.references;
  const skipped = project.flow?.castSkipped === true;
  const noFit = useVoiceNoFit(project.id, project.revision);

  async function suggest() {
    setNote(null);
    const answer = await writer.run(() => suggestCharacters(project.id));
    if (!answer) return;
    if (answer.characters.length === 0) {
      setNote(t("flow.cast.nothingNew", { defaultValue: "The writer found no characters the cast does not have yet." }));
      return;
    }
    await story.op("add_characters", { characters: answer.characters });
  }

  async function addCharacter() {
    const lock = startsInEveryShot(project) ? { [IN_EVERY_SHOT]: true } : {};
    await story.op("add_reference", { kind: "character", name: "", ...lock });
  }

  // Once there are shots, a character in none of them does not hold the film up (review M5): its card says so.
  const outOfShots = castOutOfShots(project);
  // One bright Make on the step (review M4): the first character the film still waits for.
  const firstToMake = characters.find((r) => r.images.length === 0 && !isEmptyReference(r) && !outOfShots.has(r.id))?.id ?? null;

  const owning = ownFor ? [...characters, ...places].find((r) => r.id === ownFor.id) ?? ownFor : null;

  return (
    <div className="flow-refs" data-flow-step="cast">
      <section className="flow-refs__card">
        <div className="flow-refs__head">
          <h3>{t("flow.cast.title", { defaultValue: "Cast" })}</h3>
          <span className="muted-text">{t("flow.cast.when", { defaultValue: "Decided before the shots are written, so the shots can use them." })}</span>
        </div>
        <p className="muted-text">
          {t("flow.cast.lead", { defaultValue: "Each character gets one picture. Every shot they are in uses it, so the face, the eyes and the clothes stay the same." })}
        </p>
        <div className="flow-refs__actions">
          <WriterButton label={t("flow.cast.suggest", { defaultValue: "Suggest characters from the brief" })} busy={writer.busy} off={noWriter} onClick={() => void suggest()} />
          {noWriter ? <span className="muted-text">{noWriter}</span> : null}
          <button type="button" className="secondary-button" onClick={() => void addCharacter()}>
            <PlusIcon /> {t("flow.cast.add", { defaultValue: "Add a character" })}
          </button>
          <PickVoices story={story} project={project} />
          {characters.length === 0 && !skipped ? (
            <button type="button" className="flow-refs__link" onClick={() => void story.op("set_flow", { castSkipped: true })}>
              {t("flow.cast.skip", { defaultValue: "Go on without characters" })}
            </button>
          ) : null}
        </div>
        {writer.error ? <Callout tone="error">{writer.error}</Callout> : null}
        {note ? <Callout>{note}</Callout> : null}
      </section>
      {characters.length === 0 ? (
        <div className="flow-refs__empty">
          <UserIcon width={22} height={22} />
          <p>
            {skipped
              ? t("flow.cast.noneSkipped", { defaultValue: "This film has no characters. Add one at any time." })
              : t("flow.cast.none", { defaultValue: "No characters yet. Ask the writer, or add one yourself. A film without characters works too." })}
          </p>
        </div>
      ) : (
        characters.map((reference, index) => (
          <RefCard key={reference.id} story={story} project={project} reference={reference} kind="character" onOwnPicture={setOwnFor} noWriter={noWriter} onOpenAppTab={deps.onOpenAppTab}
            brief={index > 0} primary={reference.id === firstToMake} inNoShot={outOfShots.has(reference.id)} voiceNoFit={noFit[reference.id] ?? null} />
        ))
      )}
      <section className="flow-refs__card" aria-labelledby="flow-places-h">
        <div className="flow-refs__head">
          <h4 id="flow-places-h">{t("flow.cast.places", { defaultValue: "Places (optional)" })}</h4>
          <button type="button" className="secondary-button" onClick={() => void story.op("add_reference", { kind: "place", name: "" })}>
            <PlusIcon /> {t("flow.cast.addPlace", { defaultValue: "Add a place" })}
          </button>
        </div>
        <p className="muted-text">
          {t("flow.cast.placesLead", { defaultValue: "A place the story returns to: one picked picture keeps it the same in every shot that shows it." })}
        </p>
      </section>
      {places.map((reference, index) => (
        <RefCard key={reference.id} story={story} project={project} reference={reference} kind="place" onOwnPicture={setOwnFor} noWriter={noWriter} onOpenAppTab={deps.onOpenAppTab}
          brief={characters.length + index > 0} />
      ))}
      {owning ? (
        <ReferenceImagePicker
          title={t("flow.cast.ownTitle", { defaultValue: "Add a picture of {name}", name: owning.name || t("flow.cast.unnamed", { defaultValue: "Unnamed character" }) })}
          project={project}
          imageGallery={deps.imageGallery}
          room={Math.max(1, roomFor(owning))}
          onPick={(source) => story.op("add_own_candidate", { refId: owning.id, source })}
          onClose={() => setOwnFor(null)}
        />
      ) : null}
    </div>
  );
}
