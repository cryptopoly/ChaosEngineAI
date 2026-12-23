/**
 * Step 2, Style (WP3): the film's look in words ("Write it from the brief"), 4 to 10 pictures a go made from them
 * ("Make N pictures", then "Make N more"), a picture of your own, and one picked: the picked picture becomes the
 * style's first picture, so every character picture and every shot picture gets it as a reference. "Clear the
 * others" drops the rest. A picture dropped or pasted on the step is added as your own; each picture opens large.
 * Under the pictures: the colours read from the picked one, and how shots use the style. The step may be skipped.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { storyboardOps } from "../../../api";
import { CandidateModelNote } from "../WaitingModelHelp";
import { PaletteSwatches } from "../PaletteSwatches";
import { ReferenceImagePicker } from "../ReferenceImagePicker";
import { StyleUseField } from "../StyleUseField";
import { useRefWords } from "./cast/useRefWords";
import type { FlowStepProps } from "./stepProps";
import { describeError, useWriter, useWriterOff } from "./style/useWriter";
import { writeStyleWords } from "./style/candidatesApi";
import { ImageIcon, UploadIcon } from "./style/FlowIcons";
import { Callout, CandidateTiles, CountChips, TimeLine, WriterButton } from "./style/FlowParts";
import { candidatesOf, DEFAULT_COUNT, filmStyle, inUseImage, pendingCount, pickedOf, roomFor } from "./style/flowRefsLogic";
import { useCandidateJob } from "./style/useCandidateJob";
import { usePictureDrop } from "./style/usePictureDrop";

export function StyleStep({ story, project, deps, onTab }: FlowStepProps) {
  const { t } = useTranslation("studio");
  const style = filmStyle(project);
  const [count, setCount] = useState<number>(DEFAULT_COUNT);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const words = useRefWords(style?.description ?? "", style?.id ?? null);
  const job = useCandidateJob(story, project.id, style?.id ?? null, count);
  const writer = useWriter();
  const noWriter = useWriterOff(project.id, deps.chat);
  const candidates = candidatesOf(style);
  const picked = pickedOf(style);
  const pending = pendingCount(job.job);
  const made = candidates.length;
  const skipped = project.flow?.styleSkipped === true;
  const aspect = `${project.defaults.width} / ${project.defaults.height}`;
  const inUse = inUseImage(style);
  const palette = style?.palette ?? [];

  /** The style reference, made with the words when the film has none yet; its id, or null when that failed. */
  async function ensureStyle(text: string): Promise<string | null> {
    if (style) return style.id;
    let id: string | null = null;
    try {
      const ok = await story.call?.(async (projectId, revision) => {
        const payload = await storyboardOps.addReference(projectId, revision, { kind: "style", name: "", description: text });
        id = payload.project.references.styles?.[0]?.id ?? null;
        return payload;
      });
      return ok ? id : null;
    } catch (err) {
      setProblem(describeError(err));
      return null;
    }
  }

  async function saveWords(text: string): Promise<string | null> {
    const id = await ensureStyle(text);
    if (!id) return null;
    if (style && text !== style.description && !(await story.op("edit_reference", { refId: id, description: text }))) return null;
    words.saved(text);
    return id;
  }

  async function write() {
    const answer = await writer.run(() => writeStyleWords(project.id));
    if (answer) {
      words.set(answer.text);
      await saveWords(answer.text);
    }
  }

  async function make() {
    setProblem(null);
    const text = words.value.trim();
    if (!text) return;
    const id = await saveWords(words.value);
    if (id) await job.start(count, text);
  }

  async function addOwn(source: string): Promise<boolean> {
    const id = await ensureStyle(words.value);
    return id ? await story.op("add_own_candidate", { refId: id, source }) : false;
  }

  const drop = usePictureDrop(roomFor(style), addOwn);

  const makeLabel = made
    ? t("flow.style.makeMore", { defaultValue: "Make {count} more", count })
    : t("flow.style.make", { defaultValue: "Make {count} pictures", count });
  const noWords = !words.value.trim();
  const full = style !== null && roomFor(style) < count;

  return (
    <div className={`flow-refs flow-refs__two-col flow-drop${drop.over ? " is-over" : ""}`} data-flow-step="style" tabIndex={-1} {...drop.props}>
      <section className="flow-refs__card" aria-labelledby="flow-style-h">
        <div className="flow-refs__head">
          <h3 id="flow-style-h">{t("flow.step.style", { defaultValue: "Style" })}</h3>
        </div>
        <p className="muted-text">
          {t("flow.style.lead", { defaultValue: "The look comes first. Every picture in the film uses the picked style picture as a reference, so the shots look like one film." })}
        </p>
        <label className="flow-refs__field">
          <span className="flow-refs__eyebrow">{t("flow.style.wordsLabel", { defaultValue: "The style in words" })}</span>
          <textarea
            className="text-area"
            rows={5}
            value={words.value}
            placeholder={t("flow.style.wordsPlaceholder", { defaultValue: "Materials, light, colours, film stock, era." })}
            onChange={(event) => words.set(event.target.value)}
            onBlur={() => {
              if (words.dirty) void saveWords(words.value);
            }}
          />
        </label>
        <div className="flow-refs__actions">
          <WriterButton label={t("flow.style.write", { defaultValue: "Write it from the brief" })} busy={writer.busy} off={noWriter} onClick={() => void write()} />
          {noWriter ? <span className="muted-text">{noWriter}</span> : null}
        </div>
        {writer.error ? <Callout tone="error">{writer.error}</Callout> : null}
        <div className="flow-refs__field">
          <span className="flow-refs__eyebrow" id="flow-style-count">{t("flow.style.howMany", { defaultValue: "How many" })}</span>
          <CountChips value={count} onChange={setCount} label={t("flow.style.howMany", { defaultValue: "How many" })} />
        </div>
        <div className="flow-refs__actions">
          {/* Bright until a picture is picked; then Next is the step's one bright button (review M4). */}
          <button type="button" className={picked || inUse ? "secondary-button" : "primary-button"} disabled={noWords || job.active || full || Boolean(job.price?.waiting)} onClick={() => void make()}>
            <ImageIcon />
            {makeLabel}
          </button>
          {job.active ? (
            <button type="button" className="secondary-button" onClick={() => void job.cancel()}>
              {t("flow.style.cancel", { defaultValue: "Stop making" })}
            </button>
          ) : null}
          <button type="button" className="flow-refs__link" onClick={() => setPickerOpen(true)}>
            <UploadIcon />
            {t("flow.style.own", { defaultValue: "Add a picture of your own" })}
          </button>
        </div>
        {noWords ? <p className="muted-text">{t("flow.style.wordsFirst", { defaultValue: "Write the style first, or let the writer do it." })}</p> : null}
        {full ? <Callout tone="warn">{t("flow.style.full", { defaultValue: "This one keeps up to 40 pictures. Clear the others first." })}</Callout> : null}
        <TimeLine estimate={job.price?.estimate} count={count} model={job.price?.modelName} missing={job.price?.missing} waiting={job.price?.waiting} onOpenAppTab={deps.onOpenAppTab} />
        <CandidateModelNote job={job} />
        {job.error && !job.price?.waiting ? <Callout tone="error">{job.error}</Callout> : null}
        {problem ? <Callout tone="error">{problem}</Callout> : null}
        {drop.problem ? <Callout tone="error">{drop.problem}</Callout> : null}
        {!picked && !inUse && !skipped ? (
          <div>
            <button
              type="button"
              className="flow-refs__link"
              onClick={() => {
                void story.op("set_flow", { styleSkipped: true }).then((ok) => ok && onTab("cast"));
              }}
            >
              {t("flow.style.skip", { defaultValue: "Go on without a style picture" })}
            </button>
          </div>
        ) : null}
      </section>
      <section className="flow-refs__card" aria-labelledby="flow-style-pictures">
        <div className="flow-refs__head">
          <h3 id="flow-style-pictures">{t("flow.style.pictures", { defaultValue: "Style pictures" })}</h3>
          <span className="muted-text">
            {made
              ? picked
                ? t("flow.style.madePicked", { defaultValue: "{made} made. Picked: picture {n}", made, n: candidates.indexOf(picked) + 1 })
                : t("flow.style.madeNone", { defaultValue: "{made} made. Click one to pick it.", made })
              : ""}
          </span>
          {made > 1 && picked ? (
            <button type="button" className="flow-refs__link" onClick={() => void story.op("discard_candidates", { refId: style!.id })}>
              {t("flow.style.clear", { defaultValue: "Clear the others" })}
            </button>
          ) : null}
        </div>
        {made || pending || inUse ? (
          <CandidateTiles
            projectId={project.id}
            candidates={candidates}
            picked={style?.picked ?? null}
            pending={pending}
            inUse={inUse}
            aspect={aspect}
            label={(i) => t("flow.style.pictureN", { defaultValue: "Picture {n}", n: i + 1 })}
            writerPicks={project.flow?.writerPicks}
            onPick={(candidateId) => void story.op("pick_candidate", { refId: style!.id, candidateId })}
          />
        ) : (
          <div className="flow-refs__empty">
            <ImageIcon width={22} height={22} />
            <p>{t("flow.style.empty", { defaultValue: "No style pictures yet. Write the style in words, then make {count}.", count })}</p>
          </div>
        )}
        {picked ? (
          <Callout>
            {t("flow.style.pickedNote", { defaultValue: "Picked. Every character picture and every shot picture uses this one as a reference. Edit the words and make more at any time; changing the pick marks made pictures out of date." })}
          </Callout>
        ) : inUse ? (
          <Callout>{t("flow.style.inUseNote", { defaultValue: "In the film: every character picture and every shot picture uses this one as a reference. Pick a made picture to use that one instead." })}</Callout>
        ) : made ? (
          <Callout tone="warn">{t("flow.style.noneYet", { defaultValue: "None picked yet. If none is right, change the words and make more." })}</Callout>
        ) : skipped ? (
          <Callout>{t("flow.style.skipped", { defaultValue: "Skipped: the shots get the style in words only. Make or add a picture at any time." })}</Callout>
        ) : null}
        <p className="muted-text">{t("flow.style.dropHint", { defaultValue: "Drop or paste a picture here to add it as your own." })}</p>
        {palette.length > 0 ? (
          <div className="flow-refs__field">
            <span className="flow-refs__eyebrow">{t("board.style.paletteLabel", { defaultValue: "Colours read from the pictures" })}</span>
            <PaletteSwatches
              colours={palette}
              label={t("board.style.paletteLabel", { defaultValue: "Colours read from the pictures" })}
              disabled={story.busy}
              onRemove={(index) => void story.op("edit_reference", { refId: style!.id, palette: palette.filter((_, i) => i !== index) })}
            />
          </div>
        ) : null}
        {style ? <StyleUseField story={story} project={project} /> : null}
      </section>
      {pickerOpen ? (
        <ReferenceImagePicker
          title={t("flow.style.ownTitle", { defaultValue: "Add a style picture of your own" })}
          project={project}
          imageGallery={deps.imageGallery}
          room={Math.max(1, roomFor(style))}
          onPick={addOwn}
          onClose={() => setPickerOpen(false)}
        />
      ) : null}
    </div>
  );
}
