/**
 * Step 5, Pictures (WP5): one row per shot. Make its picture, make 1, 2 or 4 more (Variations), and pick one for the
 * film; each row shows the style and cast pictures the shot's picture uses. Every picture is made with the film's one
 * picture model at the film's size (D0243 q1): there is no fast draft-picture model here. Picking another picture
 * leaves the shot's clip behind: the Clips step then asks for a clip from the new pick, and a shot that carries on
 * from this one turns out of date (`deps.py`).
 */
import { useRef, useState, type CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import type { VariationCount } from "../../../types";
import { FailureNote } from "../FailureNote";
import { useLeadHold } from "../lead/LeadHold";
import type { TFn } from "../qualityText";
import { isBatchRunning, modelsMissingReason, runLostFiles } from "../storyboardLogic";
import {
  defaultPictureCount,
  hasAnyPicture,
  hasWords,
  hasClipInFilm,
  hasPictureInFilm,
  lostFiles,
  makesPicture,
  makingSlots,
  missingPictureIds,
  perPicture,
  timesN,
  type PictureChoice,
} from "./pictures/makingLogic";
import { referencesLeft } from "./overview/filmPrice";
import { basisText, ProgressLine, RunStrip, TimeLine } from "./pictures/parts";
import { PictureRow } from "./pictures/PictureRow";
import { ShotOverlays, useShotRequests, type Overlay } from "./pictures/ShotOverlays";
import { useFlowEstimates } from "./pictures/useFlowEstimates";
import { useLostPictures } from "./pictures/useLostPictures";
import type { FlowStepProps } from "./stepProps";
import { StepModelNote } from "../WaitingModelHelp";

export function PicturesStep({ story, project, guide, deps, focus, onTab, onOpenShot }: FlowStepProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const hold = useLeadHold();
  const list = useRef<HTMLDivElement>(null);
  const [overlay, setOverlay] = useState<Overlay | null>(null);
  const [counts, setCounts] = useState<Record<string, VariationCount>>({});
  const [notices, setNotices] = useState<Record<string, { text: string; toClips: boolean }>>({});
  useShotRequests(focus, list, setOverlay);

  const shots = project.shots;
  const quality = guide?.quality ?? null;
  const gone = useLostPictures(project);
  const missing = missingPictureIds(shots, gone);
  // Counted as the step bar counts (review m6): the shots that make a picture of their own.
  const own = shots.filter(makesPicture);
  const done = own.filter((s) => hasPictureInFilm(s, gone)).length;
  const varied = own.map((s) => s.id);
  // One request prices a picture: the film's picture model at the film's size, as every picture here is made.
  const estimates = useFlowEstimates(project.id, project.revision, {
    picture: varied.length > 0 ? { what: "more-stills", shotIds: varied, count: 1, draft: false } : null,
  });
  const each = perPicture(estimates.picture);
  const model = estimates.picture?.imageModel ?? null;
  // A paused run whose shots lost their files only waits to be cleared: nothing is on its way, and Make is free.
  const batch = runLostFiles(story.batch, shots) ? null : story.batch;
  const runs = [batch, ...(story.waitingRuns ?? [])];
  // A live run has the one clock: its bar's time left. The card and the rows show none while it is (review M3).
  // Its bar carries it on too (Resume): a second Make beside it would make the same pictures twice (ST-5).
  const clockInBar = isBatchRunning(batch) || batch?.state === "paused";
  const noModel = modelsMissingReason(estimates.picture);
  const off = hold ?? noModel;
  // Shots that still need a picture but that Make leaves out: no words yet, or locked.
  const needing = own.filter((s) => !hasAnyPicture(s) || lostFiles(s, gone).picture);
  const noWords = needing.filter((s) => !s.locked && !hasWords(s));
  const lockedOut = needing.filter((s) => s.locked).length;
  const numberOf = (id: string) => shots.findIndex((s) => s.id === id) + 1;
  const target = quality?.target;
  const shape = (target ? { "--flow-ratio": `${target.width} / ${target.height}` } : {}) as CSSProperties;

  async function pick(shotId: string, choice: PictureChoice) {
    const shot = shots.find((s) => s.id === shotId);
    if (!shot || choice.picked) return;
    const hadClip = hasClipInFilm(shot);
    const ok = await story.op("pick_take", { shotId, takeId: choice.pickTake });
    if (!ok) return;
    const name = t("flow.pictures.tile.name", { defaultValue: "Picture {n}", n: choice.number });
    const behind = hadClip && !shot.takes.find((take) => take.id === choice.pickTake)?.clip;
    setNotices((current) => ({
      ...current,
      [shotId]: behind
        ? { text: t("flow.pictures.picked.clipBehind", { defaultValue: "{name} is in the film. The clip in the film was made from another picture: make one from this picture in Clips.", name }), toClips: true }
        : { text: t("flow.pictures.picked.plain", { defaultValue: "{name} is in the film.", name }), toClips: false },
    }));
  }

  if (shots.length === 0) {
    return (
      <div className="flow-make">
        <div className="flow-make__empty">
          <p>{t("flow.pictures.noShots", { defaultValue: "No shots yet. Write them first." })}</p>
          <button type="button" className="primary-button" onClick={() => onTab("shots")}>{t("flow.pictures.goShots", { defaultValue: "Go to Shots" })}</button>
        </div>
      </div>
    );
  }

  const makeAll = t("flow.pictures.makeMissing", { defaultValue: "{n, plural, one {Make a picture for the # shot without one} other {Make a picture for the # shots without one}}", n: missing.length });
  const allTime = timesN(each, missing.length);

  return (
    <div className="flow-make" style={shape} ref={list}>
      <RunStrip story={story} hold={hold} step="pictures" onTab={onTab} />
      <section className="flow-make__card" aria-label={t("flow.pictures.title", { defaultValue: "Pictures" })}>
        <ProgressLine text={t("flow.pictures.progress", { defaultValue: "{n} of {total} shots have a picked picture.", n: done, total: own.length })} done={done} total={own.length}>
          {missing.length > 0 && !clockInBar ? (
            <button type="button" data-starts-work="" className="primary-button" disabled={off !== null || story.busy} title={off ?? undefined}
              aria-describedby={noModel ? "flow-pictures-no-model" : undefined}
              onClick={() => void story.startBatch("still", missing, false, false)}>
              {makeAll}
            </button>
          ) : null}
          {/* All made: the heading and its bar say so already (STUDIO-9). */}
        </ProgressLine>
        <StepModelNote id="flow-pictures-no-model" estimate={estimates.picture} kind="image" reason={noModel} onOpenAppTab={deps.onOpenAppTab} runAnyway={story.runAnyway} />
        {noWords.length > 0 ? (
          <div className="flow-make__notice" role="note">
            <span>
              {t("flow.pictures.noWordsNote", {
                defaultValue: "{n, plural, one {Shot {shots} has no words yet, so Make leaves it out.} other {Shots {shots} have no words yet, so Make leaves them out.}}",
                n: noWords.length, shots: noWords.map((s) => numberOf(s.id)).join(", "),
              })}
            </span>
            <button type="button" className="secondary-button" onClick={() => onOpenShot(noWords[0].id, "words")}>
              {t("flow.pictures.writeWords", { defaultValue: "Write the words" })}
            </button>
          </div>
        ) : null}
        {lockedOut > 0 ? (
          <p className="muted-text">
            {t("flow.pictures.lockedNote", { defaultValue: "{n, plural, one {# locked shot has no picture: Make leaves it out.} other {# locked shots have no picture: Make leaves them out.}}", n: lockedOut })}
          </p>
        ) : null}
        {missing.length > 0 && !clockInBar ? (
          <TimeLine figure={allTime} basis={basisText(tf, allTime)}
            what={model
              ? t("flow.pictures.timeWhatModel", { defaultValue: "{n, plural, one {# picture} other {# pictures}} with {model}", n: missing.length, model })
              : t("flow.pictures.timeWhat", { defaultValue: "{n, plural, one {# picture} other {# pictures}}", n: missing.length })} />
        ) : null}
        <p className="muted-text">
          {missing.length > 0 && !clockInBar && referencesLeft(project)
            ? `${t("flow.pictures.referencesOnTop", { defaultValue: "Style and cast pictures still to make come on top." })} ` : ""}
          {target
            ? t("flow.pictures.oneModel", { defaultValue: "Every picture is made with the film's picture model at {width} × {height}, and uses the style and cast pictures shown on its row.", width: target.width, height: target.height })
            : t("flow.pictures.oneModelPlain", { defaultValue: "Every picture is made with the film's picture model at the film's size, and uses the style and cast pictures shown on its row." })}
        </p>
      </section>
      {shots.map((shot, index) => {
        const failure = guide?.failures?.find((f) => f.shotId === shot.id && f.kind === "still") ?? null;
        const notice = notices[shot.id];
        return (
          <PictureRow key={shot.id} project={project} shot={shot} number={index + 1} quality={quality}
            slots={makingSlots(runs, shot, "still")}
            failure={failure ? <FailureNote failure={failure} story={story} project={project} shot={shot} estimate={estimates.picture} noModel={noModel !== null} off={off}
              onOpenAppTab={deps.onOpenAppTab} onWords={() => onOpenShot(shot.id, "words")} /> : null}
            count={counts[shot.id] ?? defaultPictureCount(project, shot)} onCount={(n) => setCounts((c) => ({ ...c, [shot.id]: n }))}
            perPicture={each} hold={hold} makeOff={off} busy={story.busy} noClock={clockInBar} pictureLost={gone.has(shot.id)}
            unsure={guide?.unsurePictures?.includes(shot.id)} onKeep={() => void story.op("pick_take", { shotId: shot.id, takeId: shot.activeTake ?? "" })}
            notice={notice ? (
              <div className="flow-make__notice" role="status">
                <span className="muted-text">{notice.text}</span>
                {notice.toClips && !hasClipInFilm(shot) ? (
                  <button type="button" className="secondary-button" onClick={() => onTab("clips")}>{t("flow.pictures.goClips", { defaultValue: "Go to Clips" })}</button>
                ) : null}
              </div>
            ) : null}
            onPick={(choice) => void pick(shot.id, choice)}
            onMore={() => void story.startBatch("more-stills", [shot.id], false, false, { count: counts[shot.id] ?? defaultPictureCount(project, shot) })}
            onRetry={() => void story.startBatch("still", [shot.id], false, false)}
            onOpen={(takeId) => setOverlay({ kind: "view", shotId: shot.id, takeId, prefer: "still" })}
            onWords={() => onOpenShot(shot.id, "words")}
            onEdit={() => setOverlay({ kind: "edit", shotId: shot.id })}
            onTakes={() => setOverlay({ kind: "takes", shotId: shot.id })}
            onGoShots={() => onTab("shots")} />
        );
      })}
      <ShotOverlays overlay={overlay} onClose={() => setOverlay(null)} story={story} project={project} guide={guide} deps={deps} />
    </div>
  );
}
