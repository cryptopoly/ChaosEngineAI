/**
 * One character or place on the Cast step (WP3): its name and look (typed, or "Describe this character" by the
 * writer), the style picture it is made with, How many and "Make N pictures" / "Make N more", the tiles to pick one
 * from, and Remove. The picked picture becomes the reference's first picture, so every shot it is in gets it. A
 * picture dropped or pasted on the card is added as your own; each picture opens large.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardProject, StoryboardReference } from "../../../../types";
import { IN_EVERY_SHOT } from "../../../../types/storyboard";
import { saidText } from "../../../../utils/saidText";
import { isEmptyReference, isInEveryShot } from "../../castLock";
import { ProjectImage } from "../../ProjectMedia";
import { CandidateModelNote } from "../../WaitingModelHelp";
import type { UseStoryboardResult } from "../../useStoryboard";
import { describeReference } from "../style/candidatesApi";
import { ImageIcon, UploadIcon, UserIcon, WarnIcon } from "../style/FlowIcons";
import { Callout, CandidateTiles, CountChips, TimeLine, WriterButton } from "../style/FlowParts";
import { candidatesOf, DEFAULT_COUNT, inUseImage, pendingCount, pickedOf, roomFor, stylePicture } from "../style/flowRefsLogic";
import { useCandidateJob } from "../style/useCandidateJob";
import { usePictureDrop } from "../style/usePictureDrop";
import { useWriter } from "../style/useWriter";
import { useTypedText } from "../useTypedText";
import { CharacterVoice } from "../../voices/CharacterVoice";
import type { VoiceNoFit } from "../../voices/voicesApi";
import type { FlowStepProps } from "../stepProps";

export interface RefCardProps {
  story: UseStoryboardResult;
  project: StoryboardProject;
  reference: StoryboardReference;
  kind: "character" | "place";
  onOwnPicture: (reference: StoryboardReference) => void;
  /** Why the writer cannot describe it (no chat model), from the Cast step. */
  noWriter?: string | null;
  /** Its Make is the step's one bright button: the first character with no picture picked (review M4). */
  primary?: boolean;
  /** Characters only: it is in none of the shots (review M5); the card says so, beside Remove. */
  inNoShot?: boolean;
  /** Characters only: no voice here fits them (bug N), from the Cast step's lines state. */
  voiceNoFit?: VoiceNoFit | null;
  /** Not the step's first card: that one says in full why no picture can be made. */
  brief?: boolean;
  onOpenAppTab?: FlowStepProps["deps"]["onOpenAppTab"];
}

export function RefCard({ story, project, reference, kind, onOwnPicture, noWriter = null, primary = false, inNoShot = false, voiceNoFit = null, brief = false, onOpenAppTab }: RefCardProps) {
  const { t } = useTranslation("studio");
  const [count, setCount] = useState<number>(DEFAULT_COUNT);
  // A name is saved when it is left: half of one would go in the writer's asks.
  const name = useTypedText({ story, id: `refs:${reference.id}:name`, value: reference.name, onPause: false });
  const look = useTypedText({ story, id: `refs:${reference.id}:description`, value: reference.description });
  const job = useCandidateJob(story, project.id, reference.id, count);
  const writer = useWriter();
  const candidates = candidatesOf(reference);
  const picked = pickedOf(reference);
  const pending = pendingCount(job.job);
  const made = candidates.length;
  const style = stylePicture(project);
  const inUse = inUseImage(reference);
  const drop = usePictureDrop(roomFor(reference), (source) => story.op("add_own_candidate", { refId: reference.id, source }));
  const shownName = name.text.trim() || (kind === "character"
    ? t("flow.cast.unnamed", { defaultValue: "Unnamed character" })
    : t("flow.cast.unnamedPlace", { defaultValue: "Unnamed place" }));
  const character = kind === "character";

  async function describe() {
    await name.save();
    const answer = await writer.run(() => describeReference(project.id, reference.id, name.text));
    if (answer) look.put(answer.text);
  }

  async function make() {
    const text = look.text.trim();
    if (!text) return;
    await name.save();
    await look.save();
    await job.start(count, text);
  }

  const full = roomFor(reference) < count;
  const makeLabel = made
    ? t("flow.style.makeMore", { defaultValue: "Make {count} more", count })
    : t("flow.style.make", { defaultValue: "Make {count} pictures", count });
  return (
    <section
      className={`flow-refs__card flow-drop${drop.over ? " is-over" : ""}`}
      aria-label={shownName}
      data-ref={reference.id}
      tabIndex={-1}
      {...drop.props}
    >
      <div className="flow-refs__cast-card">
        <div className="flow-refs__col">
          <label className="flow-refs__field">
            <span className="flow-refs__eyebrow">{t("flow.cast.name", { defaultValue: "Name" })}</span>
            <input
              className="text-input"
              {...name.field}
              placeholder={t("flow.cast.name", { defaultValue: "Name" })}
            />
          </label>
          {name.notice}
          <label className="flow-refs__field">
            <span className="flow-refs__eyebrow">
              {character ? t("flow.cast.look", { defaultValue: "How they look" }) : t("flow.cast.placeLook", { defaultValue: "What it looks like" })}
            </span>
            <textarea
              className="text-area"
              rows={4}
              {...look.field}
              placeholder={character
                ? t("flow.cast.lookPlaceholder", { defaultValue: "Face, age, eyes, hair, build, clothes." })
                : t("flow.cast.placePlaceholder", { defaultValue: "What is there, materials, light." })}
            />
          </label>
          {look.notice}
          <div className="flow-refs__actions">
            <WriterButton
              label={character ? t("flow.cast.describe", { defaultValue: "Describe this character" }) : t("flow.cast.describePlace", { defaultValue: "Describe this place" })}
              busy={writer.busy}
              off={noWriter}
              onClick={() => void describe()}
            />
          </div>
          {writer.error ? <Callout tone="error">{writer.error}</Callout> : null}
          {isEmptyReference(reference) ? (
            <p className="muted-text" role="note">
              {t("cast.emptyNote", { defaultValue: "Empty: give it a name, a few words or a picture, or remove it. Until then no shot uses it." })}
            </p>
          ) : null}
          <div className="flow-ref-strip">
            <span className="flow-refs__eyebrow">{t("flow.cast.madeWith", { defaultValue: "Made with" })}</span>
            {style ? (
              <span className="flow-ref">
                <ProjectImage projectId={project.id} rel={style.path} version={style.hash} thumb={128} />
                {t("flow.step.style", { defaultValue: "Style" })}
              </span>
            ) : (
              <span className="flow-ref flow-ref--missing">
                <WarnIcon width={12} height={12} />
                {t("flow.cast.noStyle", { defaultValue: "No style picked" })}
              </span>
            )}
          </div>
          {job.price?.note ? <Callout tone="warn">{saidText("studio:castNote.", job.price.noteSay, job.price.note)}</Callout> : null}
          <div className="flow-refs__actions">
            {/* The same How many control as Style's (review m13). */}
            <CountChips value={count} onChange={setCount} label={t("flow.style.howMany", { defaultValue: "How many" })} />
            <button type="button" data-starts-work="" className={primary ? "primary-button" : "secondary-button"} disabled={!look.text.trim() || job.active || full || job.noModel}
              aria-label={`${makeLabel}: ${shownName}`} aria-describedby={job.noModel ? `${reference.id}-no-model` : undefined} onClick={() => void make()}>
              <ImageIcon />
              {makeLabel}
            </button>
            {job.active ? (
              <button type="button" className="secondary-button" onClick={() => void job.cancel()}>
                {t("flow.style.cancel", { defaultValue: "Stop making" })}
              </button>
            ) : null}
          </div>
          <TimeLine reasonId={`${reference.id}-no-model`} estimate={job.price?.estimate} count={count} model={job.price?.modelName} missing={job.price?.missing} waiting={job.price?.waiting} brief={brief} onOpenAppTab={onOpenAppTab} />
          {full ? <Callout tone="warn">{t("flow.style.full", { defaultValue: "This one keeps up to 40 pictures. Clear the others first." })}</Callout> : null}
          <CandidateModelNote job={job} />
          {job.error && !job.noModel ? <Callout tone="error">{job.error}</Callout> : null}
          {drop.problem ? <Callout tone="error">{drop.problem}</Callout> : null}
          {character ? (
            <label className="flow-refs__check">
              <input
                type="checkbox"
                checked={isInEveryShot(reference)}
                onChange={(event) => void story.op("edit_reference", { refId: reference.id, [IN_EVERY_SHOT]: event.target.checked })}
              />
              {t("flow.cast.everyShot", { defaultValue: "In every shot" })}
            </label>
          ) : null}
          {character ? <CharacterVoice story={story} project={project} reference={reference} name={shownName} noFit={voiceNoFit} /> : null}
          {inNoShot ? (
            <Callout>{t("flow.cast.inNoShot", { defaultValue: "{name} is in none of the shots, so the film does not wait for this picture. Tick {name} in a shot on Shots, or remove this card.", name: shownName })}</Callout>
          ) : null}
          <div className="flow-refs__actions">
            <button type="button" className="flow-refs__link" onClick={() => onOwnPicture(reference)}>
              <UploadIcon />
              {t("flow.style.own", { defaultValue: "Add a picture of your own" })}
            </button>
            <button type="button" className="flow-refs__link" onClick={() => void story.op("remove_reference", { refId: reference.id })}>
              {t("flow.cast.remove", { defaultValue: "Remove {name}", name: shownName })}
            </button>
          </div>
        </div>
        <div className="flow-refs__col">
          <div className="flow-refs__head">
            <span className="muted-text">
              {made
                ? picked
                  ? t("flow.style.madePicked", { defaultValue: "{made} made. Picked: picture {n}", made, n: candidates.indexOf(picked) + 1 })
                  : t("flow.style.madeNone", { defaultValue: "{made} made. Click one to pick it.", made })
                : ""}
            </span>
            {made > 1 && picked ? (
              <button type="button" className="flow-refs__link" onClick={() => void story.op("discard_candidates", { refId: reference.id })}>
                {t("flow.style.clear", { defaultValue: "Clear the others" })}
              </button>
            ) : null}
          </div>
          {made || pending || inUse ? (
            <CandidateTiles
              projectId={project.id}
              candidates={candidates}
              picked={reference.picked ?? null}
              pending={pending}
              inUse={inUse}
              portrait={character}
              aspect={`${project.defaults.width} / ${project.defaults.height}`}
              label={(i) => `${shownName} ${i + 1}`}
              writerPicks={project.flow?.writerPicks}
              onPick={(candidateId) => void story.op("pick_candidate", { refId: reference.id, candidateId })}
            />
          ) : (
            <div className="flow-refs__empty">
              <UserIcon width={22} height={22} />
              <p>
                {look.text.trim()
                  ? t("flow.cast.emptyReady", { defaultValue: "Make {count} pictures of {name} and pick one.", count, name: shownName })
                  : character
                    ? t("flow.cast.emptyNoLook", { defaultValue: "Describe the character first, or let the writer do it." })
                    : t("flow.cast.emptyNoPlace", { defaultValue: "Describe the place first, or let the writer do it." })}
              </p>
            </div>
          )}
          {made && !picked ? <Callout tone="warn">{t("flow.cast.pickOne", { defaultValue: "Pick one. If none is right, change the words and make more." })}</Callout> : null}
          {picked ? <Callout>{t("flow.cast.pickedNote", { defaultValue: "Picked. Every shot with {name} uses this picture.", name: shownName })}</Callout> : null}
          {inUse && !picked ? <Callout>{t("flow.cast.inUseNote", { defaultValue: "In the film: every shot with {name} uses this picture. Pick a made picture to use that one instead.", name: shownName })}</Callout> : null}
          <p className="muted-text">{t("flow.style.dropHint", { defaultValue: "Drop or paste a picture here to add it as your own." })}</p>
        </div>
      </div>
    </section>
  );
}
