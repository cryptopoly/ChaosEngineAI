/**
 * One shot on the Clips step: its picked picture (what its clips start from), its Draft or Full size switch, its clips
 * (a click picks one for the film), the ones on their way, "Make at full size" on a draft, and Variations: 1, 2 or 4
 * more clips from the picked picture at the shot's size, with what they take.
 */
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { StoryboardFailure, StoryboardProject, StoryboardQuality, StoryboardShot, VariationCount } from "../../../../types";
import { failureSentence } from "../../failureText";
import { ProjectImage } from "../../ProjectMedia";
import type { TFn } from "../../qualityText";
import {
  canMakeClip,
  clipChoices,
  lostFiles,
  makesPicture,
  ownFootage,
  pickedPicture,
  pictureChoices,
  shotSize,
  timesN,
  type ClipChoice,
  type MakingSlot,
  type SizeKind,
  type TimeFigure,
} from "../pictures/makingLogic";
import { LostNote } from "../pictures/LostNote";
import { FileMissing, FlowTile, MakingTile, MoreTile, timeText } from "../pictures/parts";
import { SizeSwitch } from "./SizeSwitch";
import { WriterPick } from "../rest/DoTheRest";
import { isWriterPick } from "../rest/restLogic";
import { ClipMusicNote } from "../../sound/ClipMusicNote";
import { ClipLinesNote } from "../../voices/ClipLinesNote";
import { clipBehind } from "../../variations/variationsLogic";
import { ClipLookNote } from "./ClipLookNote";

export interface ClipRowProps {
  project: StoryboardProject;
  shot: StoryboardShot;
  number: number;
  quality: StoryboardQuality | null;
  slots: MakingSlot[];
  failure: StoryboardFailure | null;
  count: VariationCount;
  onCount: (count: VariationCount) => void;
  /** The time of one clip of this shot at its own size, and at the full size. */
  perClip: TimeFigure | null;
  perFullClip: TimeFigure | null;
  /** Why picking and the size switch are off (the lead holds the project), or null. */
  hold: string | null;
  /** Why making is off (the lead holds the project, or no video model is installed), or null. */
  makeOff: string | null;
  busy: boolean;
  notice?: React.ReactNode;
  onSize: (size: SizeKind) => void;
  onPick: (clip: ClipChoice) => void;
  onMore: () => void;
  onFull: (clip: ClipChoice) => void;
  onRetry: () => void;
  onOpen: (takeId: string) => void;
  onTakes: () => void;
  onGoPictures: () => void;
  /** A run is live: its bar has the one clock, so the row shows no time of its own (review M3). */
  noClock?: boolean;
  /** B1491: keep (or mute again) the clip's own sound when music was found in it. */
  onKeepMusic?: (keep: boolean) => void;
  /** D0260: a clip heard not to say its lines: move them to a voice, or make the clip again (also D0234: a clip the
   * picture check found wrong). */
  onLinesVoice?: (lineIds: string[]) => void;
  onRemake?: () => void;
  /** The shot lost its clip, and its picture's file is gone too (ST-7, `useLostPictures`). */
  pictureLost?: boolean;
  /** The shot editor, where a missing file is pointed at. */
  onEdit: () => void;
}

export function ClipRow(props: ClipRowProps) {
  const { project, shot, number, quality, slots, failure, count, perClip, perFullClip, hold, makeOff, busy } = props;
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const title = shot.title || t("board.shot.untitled", { defaultValue: "Shot {n}", n: number });
  const clips = clipChoices(shot, quality);
  // The picture's own file, looked for as it is shown: gone, no new clip can start from it (ST-7).
  const [sourceGone, setSourceGone] = useState(false);
  const gone = new Set(props.pictureLost ? [shot.id] : []);
  const lost = lostFiles(shot, gone);
  const source = pickedPicture(shot, gone);
  const sourceNumber = source ? pictureChoices(shot, quality).find((p) => p.picked)?.number ?? null : null;
  const size = shotSize(shot);
  const locked = shot.locked ? t("flow.clips.row.locked", { defaultValue: "Shot {n} is locked. Unlock it in Shots to make clips.", n: number }) : null;
  const off = makeOff ?? locked;
  // Why Variations is off, in a few words on the row (STUDIO-11).
  const moreWhy = makeOff !== null
    ? makeOff === hold ? t("flow.make.whyLead", { defaultValue: "Do the rest is running" }) : t("flow.clips.more.whyModel", { defaultValue: "No clip model can run" })
    : locked ? t("flow.make.whyLocked", { defaultValue: "The shot is locked" }) : null;
  const sizeOff = hold ?? locked;
  const can = canMakeClip(shot, gone);
  const needsPicture = makesPicture(shot) && !source;

  let from: React.ReactNode;
  if (shot.startFrom === "upload") from = <span className="muted-text">{t("flow.clips.row.upload", { defaultValue: "Your own footage." })}</span>;
  else if (shot.startFrom === "previous-shot") from = <span className="muted-text">{t("flow.clips.row.previous", { defaultValue: "Starts from the end of the shot before." })}</span>;
  else if (shot.startFrom === "text") from = <span className="muted-text">{t("flow.clips.row.text", { defaultValue: "Starts from its words." })}</span>;
  else if (source) {
    from = (
      <>
        {/* Small: the clip is what this step is about (STUDIO-10). */}
        <span className="flow-make__from">
          <span className="flow-make__source">
            <ProjectImage projectId={project.id} rel={source.still} version={source.hashes.still} thumb={256} alt={t("flow.clips.row.sourceAlt", { defaultValue: "The picked picture" })} onGone={setSourceGone} />
          </span>
          {sourceGone ? <FileMissing /> : <span className="muted-text">{t("flow.clips.row.startsFrom", { defaultValue: "Starts from picture {n}.", n: sourceNumber ?? 1 })}</span>}
        </span>
      </>
    );
  } else if (lost.picture) from = <span><FileMissing /></span>;
  else from = <span className="muted-text">{t("flow.clips.row.noPicture", { defaultValue: "No picked picture yet." })}</span>;

  const clipName = (clip: ClipChoice) =>
    clip.picture > 0
      ? t("flow.clips.tile.nameFrom", { defaultValue: "Clip {n} · from picture {picture}", n: clip.number, picture: clip.picture })
      : t("flow.clips.tile.name", { defaultValue: "Clip {n}", n: clip.number });

  let body: React.ReactNode;
  if (shot.startFrom === "upload" && clips.length === 0) {
    body = <div className="flow-make__empty"><p>{t("flow.clips.row.uploadEmpty", { defaultValue: "Import its footage in the shot's editor." })}</p></div>;
  } else if (needsPicture && clips.length === 0) {
    body = (
      <div className="flow-make__empty">
        <p>{t("flow.clips.row.pickFirst", { defaultValue: "Pick a picture for this shot first." })}</p>
        <button type="button" className="secondary-button" onClick={props.onGoPictures}>{t("flow.clips.goPictures", { defaultValue: "Go to Pictures" })}</button>
      </div>
    );
  } else {
    body = (
      <div className="flow-make__tiles">
        {clips.map((clip) => (
          <FlowTile key={clip.take.id} projectId={project.id} take={clip.take} kind="clip" still={clipBehind(clip.take) ? null : clip.take.still} name={clipName(clip)} picked={clip.picked} lost={lost.clip && clip.picked} caption
            disabled={busy || hold !== null} disabledTitle={hold ?? undefined}
            badges={<>
              {clip.size === "draft"
                ? <span className="badge warning">{t("flow.clips.size.draft", { defaultValue: "Draft" })}</span>
                : clip.smaller ? <span className="badge muted">{`${clip.smaller.width} × ${clip.smaller.height}`}</span>
                : <span className="badge success">{t("flow.clips.size.full", { defaultValue: "Full size" })}</span>}
              {clip.picked && isWriterPick(project, clip.take.id) ? <WriterPick /> : null}
            </>}
            tools={(clip.size === "draft" || clip.smaller) && shot.startFrom !== "upload" ? (
              <button type="button" className="secondary-button" disabled={off !== null} title={off ?? timeText(tf, perFullClip)} onClick={() => props.onFull(clip)}>
                {t("flow.clips.tile.makeFull", { defaultValue: "Make at full size" })}
              </button>
            ) : null}
            onPick={() => props.onPick(clip)} onOpen={() => props.onOpen(clip.take.id)} />
        ))}
        {slots.map((slot, i) => (
          <MakingTile key={slot.key} slot={slot}
            name={slot.variation
              ? t("board.batch.clipOf", { defaultValue: "Clip {n} of {total}", n: slot.variation.n, total: slot.variation.total })
              : t("flow.clips.tile.name", { defaultValue: "Clip {n}", n: clips.length + i + 1 })} />
        ))}
        {can ? (
          <MoreTile idBase={`clips-${shot.id}`} count={count} onCount={props.onCount}
            label={clips.some((c) => c.fromPicked) || (!makesPicture(shot) && clips.length > 0) ? t("flow.clips.more.again", { defaultValue: "More clips" }) : t("flow.clips.more.first", { defaultValue: "Make clips" })}
            time={props.noClock ? "" : timeText(tf, timesN(perClip, count))} disabled={off !== null || sourceGone} title={off ?? undefined}
            why={moreWhy ?? (sourceGone ? t("flow.missing.badge", { defaultValue: "File missing" }) : null)} onMake={props.onMore} />
        ) : null}
      </div>
    );
  }

  return (
    <section className="flow-make__row flow-make__row--clips" data-shot-row={shot.id} tabIndex={-1} aria-label={t("flow.clips.row.label", { defaultValue: "Shot {n}: {title}", n: number, title })}>
      <div className="flow-make__meta">
        <div className="flow-make__title">
          <span className="flow-make__n" aria-hidden="true">{number}</span>
          <strong>{title}</strong>
          <span className="muted-text">{t("flow.clips.row.seconds", { defaultValue: "{n} s", n: shot.seconds })}</span>
        </div>
        {from}
        {shot.startFrom !== "upload" ? (
          // The size the next clips are made at; each clip's own tile says the size it is (review m5).
          <span className="flow-make__size">
            <span className="flow-make__eyebrow" aria-hidden="true">{t("flow.clips.size.next", { defaultValue: "New clips" })}</span>
            <SizeSwitch value={size} label={t("flow.clips.size.ofShot", { defaultValue: "New clips of shot {n}", n: number })} disabled={busy || sizeOff !== null}
              title={sizeOff ?? undefined} onChange={props.onSize} />
          </span>
        ) : null}
        {shot.takes.length > 1 ? (
          <div className="flow-make__meta-tools">
            <button type="button" className="secondary-button" onClick={props.onTakes}>{t("flow.pictures.row.allTakes", { defaultValue: "All pictures and clips ({n})", n: shot.takes.length })}</button>
          </div>
        ) : null}
      </div>
      <div className="flow-make__meta">
        {body}
        {!lost.clip ? null : ownFootage(shot) ? (
          <LostNote text={t("flow.missing.footage", { defaultValue: "The file of your footage is missing." })} onFind={props.onEdit} />
        ) : needsPicture ? (
          <LostNote text={t("flow.missing.both", { defaultValue: "The files of this clip and its picture are missing. Make the picture again first." })} onFind={props.onEdit}>
            <button type="button" className="secondary-button" onClick={props.onGoPictures}>{t("flow.clips.goPictures", { defaultValue: "Go to Pictures" })}</button>
          </LostNote>
        ) : (
          <LostNote text={t("flow.missing.clip", { defaultValue: "The file of this clip is missing." })} onFind={props.onEdit}>
            <button type="button" className="secondary-button" disabled={off !== null || busy} title={off ?? undefined} onClick={props.onRetry}>
              {t("flow.missing.makeClip", { defaultValue: "Make a new clip" })}
            </button>
          </LostNote>
        )}
        {failure ? (
          <div className="callout warning flow-make__notice" role="note">
            <span>{failureSentence(tf, failure)}</span>
            <button type="button" className="secondary-button" disabled={off !== null || !can} title={off ?? undefined} onClick={props.onRetry}>
              {t("flow.clips.row.retry", { defaultValue: "Try again" })}
            </button>
          </div>
        ) : null}
        {locked ? <p className="muted-text">{locked}</p> : null}
        {props.onKeepMusic ? <ClipMusicNote shot={shot} disabled={hold !== null} onKeep={props.onKeepMusic} /> : null}
        {props.onLinesVoice && props.onRemake ? (
          <ClipLinesNote shot={shot} disabled={hold !== null || busy} onVoice={props.onLinesVoice}
            onRemake={off === null ? props.onRemake : () => undefined} />
        ) : null}
        {props.onRemake ? (
          <ClipLookNote shot={shot} disabled={hold !== null || busy || off !== null} onRemake={props.onRemake} />
        ) : null}
        {props.notice}
      </div>
    </section>
  );
}
