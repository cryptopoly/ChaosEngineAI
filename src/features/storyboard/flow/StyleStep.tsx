/**
 * Step 2, Style (WP3): the film's look in words ("Write it from the brief"), 4 to 10 pictures a go made from them
 * ("Make N pictures", then "Make N more"), a picture of your own, and one picked: the picked picture becomes the
 * style's first picture, which the characters' pictures and the shots are made from (`styleReach`). "Clear the
 * others" drops the rest. A picture dropped or pasted on the step is added as your own; each picture opens large.
 * Under the pictures: the colours read from the picked one, and how shots use the style. The step may be skipped.
 */
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { runStoryboardOp } from "../../../api";
import { CandidateModelNote } from "../WaitingModelHelp";
import { PaletteSwatches } from "../PaletteSwatches";
import { ReferenceImagePicker } from "../ReferenceImagePicker";
import { StyleUseField } from "../StyleUseField";
import { useTypedText } from "./useTypedText";
import type { FlowStepProps } from "./stepProps";
import { errorText } from "../../../utils/errorText";
import { useWriter, useWriterOff } from "./style/useWriter";
import { writeStyleWords } from "./style/candidatesApi";
import { ImageIcon, UploadIcon } from "./style/FlowIcons";
import { Callout, CandidateTiles, CountChips, TimeLine, WriterButton } from "./style/FlowParts";
import { candidatesOf, DEFAULT_COUNT, filmStyle, inUseImage, pendingCount, pickedOf, roomFor, styleReach } from "./style/flowRefsLogic";
import { useCandidateJob } from "./style/useCandidateJob";
import { usePictureDrop } from "./style/usePictureDrop";

export function StyleStep({ story, project, deps, onTab }: FlowStepProps) {
  const { t } = useTranslation("studio");
  const style = filmStyle(project);
  const [count, setCount] = useState<number>(DEFAULT_COUNT);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const words = useTypedText({ story, id: "style:words", value: style?.description ?? "" });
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

  /** One at a time: a second click or drop meanwhile gets the same style. */
  const making = useRef<Promise<string | null> | null>(null);
  const ensureStyle = () => (making.current ??= makeStyle().finally(() => { making.current = null; }));

  /** The style reference with the words in it, made when the film has none yet; its id, or null when that failed. */
  async function makeStyle(): Promise<string | null> {
    const saved = await words.save();
    const found = saved ? filmStyle(saved) : style;
    if (found || !saved) return found?.id ?? null;
    let id: string | null = null;
    try {
      const ok = await story.call?.(async (projectId, revision) => {
        const payload = await runStoryboardOp(projectId, revision, "add_reference", { kind: "style", name: "" });
        id = payload.project.references.styles?.[0]?.id ?? null;
        return payload;
      });
      return ok ? id : null;
    } catch (err) {
      setProblem(errorText(err));
      return null;
    }
  }

  async function write() {
    const answer = await writer.run(() => writeStyleWords(project.id));
    if (answer) words.put(answer.text);
  }

  async function make() {
    setProblem(null);
    const text = words.text.trim();
    if (!text) return;
    const id = await ensureStyle();
    if (id) await job.start(count, text, id);
  }

  async function addOwn(source: string): Promise<boolean> {
    const id = await ensureStyle();
    return id ? await story.op("add_own_candidate", { refId: id, source }) : false;
  }

  const drop = usePictureDrop(roomFor(style), addOwn);

  const makeLabel = made
    ? t("flow.style.makeMore", { defaultValue: "Make {count} more", count })
    : t("flow.style.make", { defaultValue: "Make {count} pictures", count });
  /** What the shots get now, in the words of "How shots use the style" below (SF-19). */
  const reach = {
    picture: t("filmSteps.style.reachPicture", { defaultValue: "Characters and shots use it as a reference, where the pictures model takes one; once a character has a picture, the shots get the style in words." }),
    cast: t("filmSteps.style.reachCast", { defaultValue: "Characters use it as a reference. The shots get the style in words, since a character has a picture that carries the look." }),
    words: t("filmSteps.style.reachWords", { defaultValue: "Characters use it as a reference; the shots get the style in words, as chosen below." }),
    off: t("filmSteps.style.reachOff", { defaultValue: "Characters use it as a reference; the shots leave the style out, as chosen below." }),
  }[styleReach(project)];
  const noWords = !words.text.trim();
  const full = style !== null && roomFor(style) < count;

  return (
    <div className={`flow-refs flow-refs__two-col flow-drop${drop.over ? " is-over" : ""}`} data-flow-step="style" tabIndex={-1} {...drop.props}>
      <section className="flow-refs__card" aria-labelledby="flow-style-h">
        <div className="flow-refs__head">
          <h3 id="flow-style-h">{t("flow.step.style", { defaultValue: "Style" })}</h3>
        </div>
        <p className="muted-text">
          {t("filmSteps.style.lead", { defaultValue: "The look comes first: the picked style picture makes the shots look like one film. The characters' pictures are made from it, and the shots too until a character has a picture. From then on that picture carries the look, and the shots get the style in words." })}
        </p>
        <label className="flow-refs__field">
          <span className="flow-refs__eyebrow">{t("flow.style.wordsLabel", { defaultValue: "The style in words" })}</span>
          <textarea
            className="text-area"
            rows={5}
            {...words.field}
            placeholder={t("flow.style.wordsPlaceholder", { defaultValue: "Materials, light, colours, film stock, era." })}
          />
        </label>
        {words.notice}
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
          <button type="button" data-starts-work="" className={picked || inUse ? "secondary-button" : "primary-button"} disabled={noWords || job.active || full || job.noModel}
            aria-describedby={job.noModel ? "flow-style-no-model" : undefined} onClick={() => void make()}>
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
        <TimeLine reasonId="flow-style-no-model" estimate={job.price?.estimate} count={count} model={job.price?.modelName} missing={job.price?.missing} waiting={job.price?.waiting} onOpenAppTab={deps.onOpenAppTab} />
        <CandidateModelNote job={job} />
        {job.error && !job.noModel ? <Callout tone="error">{job.error}</Callout> : null}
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
            {t("filmSteps.style.picked", { defaultValue: "Picked. {reach} Edit the words and make more at any time; changing the pick marks made pictures out of date.", reach })}
          </Callout>
        ) : inUse ? (
          <Callout>{t("filmSteps.style.inUse", { defaultValue: "In the film. {reach} Pick a made picture to use that one instead.", reach })}</Callout>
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
