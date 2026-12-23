/**
 * One shot on the Pictures step: its number, title, length and words, the references its picture uses, its pictures
 * (a click picks one for the film), the ones on their way, and Variations: 1, 2 or 4 more with the film's picture
 * model, with what they take.
 */
import { useTranslation } from "react-i18next";
import type { StoryboardFailure, StoryboardProject, StoryboardQuality, StoryboardShot, VariationCount } from "../../../../types";
import { failureSentence } from "../../failureText";
import type { TFn } from "../../qualityText";
import { hasWords, lostFiles, makesPicture, pictureChoices, shotReferences, timesN, type MakingSlot, type PictureChoice, type TimeFigure } from "./makingLogic";
import { LostNote } from "./LostNote";
import { FlowTile, MakingTile, MoreTile, RefStrip, timeText } from "./parts";
import { WriterPick } from "../rest/DoTheRest";
import { isWriterPick } from "../rest/restLogic";

export interface PictureRowProps {
  project: StoryboardProject;
  shot: StoryboardShot;
  number: number;
  quality: StoryboardQuality | null;
  slots: MakingSlot[];
  failure: StoryboardFailure | null;
  count: VariationCount;
  onCount: (count: VariationCount) => void;
  /** The time of one picture. */
  perPicture: TimeFigure | null;
  /** Why picking is off (the lead holds the project), or null. */
  hold: string | null;
  /** Why making is off (the lead holds the project, or no picture model is installed), or null. */
  makeOff: string | null;
  busy: boolean;
  /** A note under the row ("Picture 2 is in the film…"), with its buttons. */
  notice?: React.ReactNode;
  onPick: (choice: PictureChoice) => void;
  onMore: () => void;
  onRetry: () => void;
  onOpen: (takeId: string) => void;
  /** The shot's words, on Shots. */
  onWords: () => void;
  /** The shot's other settings (start, end frame, vocal, footage, seed) in the shot editor. */
  onEdit: () => void;
  onTakes: () => void;
  onGoShots: () => void;
  /** A run is live: its bar has the one clock, so the row shows no time of its own (review M3). */
  noClock?: boolean;
  /** The shot lost its clip, and its picture's file is gone too (ST-7, `useLostPictures`). */
  pictureLost?: boolean;
  /** The picture may not match the words or the picture model (`guide.unsurePictures`, a film from before they were noted). */
  unsure?: boolean;
  /** The person says that the picture is right as it is. */
  onKeep?: () => void;
}

export function PictureRow(props: PictureRowProps) {
  const { project, shot, number, quality, slots, failure, count, perPicture, hold, makeOff, busy } = props;
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const title = shot.title || t("board.shot.untitled", { defaultValue: "Shot {n}", n: number });
  const choices = pictureChoices(shot, quality);
  const locked = shot.locked ? t("flow.pictures.row.locked", { defaultValue: "Shot {n} is locked. Unlock it in Shots to make pictures.", n: number }) : null;
  const off = makeOff ?? locked;
  // Why Variations is off, in a few words on the row (STUDIO-11).
  const moreWhy = makeOff !== null
    ? makeOff === hold ? t("flow.make.whyLead", { defaultValue: "Do the rest is running" }) : t("flow.pictures.more.whyModel", { defaultValue: "No picture model can run" })
    : locked ? t("flow.make.whyLocked", { defaultValue: "The shot is locked" }) : null;
  const ownPicture = makesPicture(shot);
  const words = hasWords(shot);
  const made = choices.length > 0;
  const refs = shotReferences(project, shot);
  const lost = ownPicture && (lostFiles(shot).picture || props.pictureLost === true);

  let body: React.ReactNode;
  if (shot.startFrom === "upload") {
    body = <div className="flow-make__empty"><p>{t("flow.pictures.row.upload", { defaultValue: "This shot is your own footage: it needs no picture." })}</p></div>;
  } else if (!ownPicture) {
    body = (
      <div className="flow-make__empty">
        <p>{shot.startFrom === "previous-shot"
          ? t("flow.pictures.row.previous", { defaultValue: "This shot carries on from the end of the shot before: it needs no picture of its own." })
          : t("flow.pictures.row.text", { defaultValue: "This shot starts from its words: it needs no picture." })}</p>
      </div>
    );
  } else if (!words && !made) {
    body = (
      <div className="flow-make__empty">
        <p>{t("flow.pictures.row.noWords", { defaultValue: "Write what we see in this shot first." })}</p>
        <button type="button" className="secondary-button" onClick={props.onGoShots}>{t("flow.pictures.goShots", { defaultValue: "Go to Shots" })}</button>
      </div>
    );
  } else {
    body = (
      <div className="flow-make__tiles">
        {choices.map((choice) => {
          const name = t("flow.pictures.tile.name", { defaultValue: "Picture {n}", n: choice.number });
          return (
            <FlowTile key={choice.key} projectId={project.id} take={choice.take} kind="picture" name={name} picked={choice.picked} lost={lost && choice.picked}
              disabled={busy || hold !== null} disabledTitle={hold ?? undefined}
              badges={<>
                {choice.draft ? <span className="badge warning">{t("flow.pictures.tile.draft", { defaultValue: "Small draft" })}</span> : null}
                {choice.picked && isWriterPick(project, shot.activeTake) ? <WriterPick /> : null}
              </>}
              onPick={() => props.onPick(choice)} onOpen={() => props.onOpen(choice.take.id)} />
          );
        })}
        {slots.map((slot, i) => (
          <MakingTile key={slot.key} slot={slot}
            name={slot.variation
              ? t("board.batch.pictureOf", { defaultValue: "Picture {n} of {total}", n: slot.variation.n, total: slot.variation.total })
              : t("flow.pictures.tile.name", { defaultValue: "Picture {n}", n: choices.length + i + 1 })} />
        ))}
        <MoreTile idBase={`pictures-${shot.id}`} count={count} onCount={props.onCount}
          label={made ? t("flow.pictures.more.again", { defaultValue: "More pictures" }) : t("flow.pictures.more.first", { defaultValue: "Make pictures" })}
          time={props.noClock ? "" : timeText(tf, timesN(perPicture, count))} disabled={off !== null || !words} title={off ?? undefined} why={moreWhy} onMake={props.onMore} />
      </div>
    );
  }

  return (
    <section className="flow-make__row" data-shot-row={shot.id} tabIndex={-1} aria-label={t("flow.pictures.row.label", { defaultValue: "Shot {n}: {title}", n: number, title })}>
      <div className="flow-make__meta">
        <div className="flow-make__title">
          <span className="flow-make__n" aria-hidden="true">{number}</span>
          <strong>{title}</strong>
          <span className="muted-text">{t("flow.pictures.row.seconds", { defaultValue: "{n} s", n: shot.seconds })}</span>
        </div>
        {shot.stillPrompt.trim() ? <p className="flow-make__words">{shot.stillPrompt}</p> : null}
        {ownPicture ? (
          <>
            <span className="flow-make__eyebrow">{t("flow.pictures.refs.title", { defaultValue: "References" })}</span>
            <RefStrip projectId={project.id} refs={refs} label={t("flow.pictures.refs.label", { defaultValue: "References of shot {n}", n: number })} />
          </>
        ) : null}
        <div className="flow-make__meta-tools">
          <button type="button" className="secondary-button" onClick={props.onWords}>{t("flow.pictures.row.words", { defaultValue: "Edit the words" })}</button>
          <button type="button" className="secondary-button" onClick={props.onEdit}>{t("flow.pictures.row.edit", { defaultValue: "More settings" })}</button>
          {shot.takes.length > 1 ? (
            <button type="button" className="secondary-button" onClick={props.onTakes}>
              {t("flow.pictures.row.allTakes", { defaultValue: "All pictures and clips ({n})", n: shot.takes.length })}
            </button>
          ) : null}
        </div>
      </div>
      <div className="flow-make__meta">
        {body}
        {lost ? (
          <LostNote text={t("flow.missing.picture", { defaultValue: "The file of this picture is missing." })} onFind={props.onEdit}>
            <button type="button" className="secondary-button" disabled={off !== null || busy || !words} title={off ?? undefined} onClick={props.onRetry}>
              {t("flow.missing.makePicture", { defaultValue: "Make a new picture" })}
            </button>
          </LostNote>
        ) : null}
        {props.unsure && !lost && slots.length === 0 ? (
          <div className="callout warning flow-make__notice" role="note">
            <span>{t("flow.pictures.row.unsure", { defaultValue: "This picture may not match the shot's words or the picture model: they may have changed after it was made." })}</span>
            <button type="button" className="secondary-button" disabled={off !== null || busy || !words} title={off ?? undefined} onClick={props.onRetry}>
              {t("flow.missing.makePicture", { defaultValue: "Make a new picture" })}
            </button>
            <button type="button" className="secondary-button" disabled={hold !== null || busy} title={hold ?? undefined} onClick={props.onKeep}>
              {t("flow.pictures.row.keep", { defaultValue: "Keep this picture" })}
            </button>
          </div>
        ) : null}
        {failure ? (
          <div className="callout warning flow-make__notice" role="note">
            <span>{failureSentence(tf, failure)}</span>
            <button type="button" className="secondary-button" disabled={off !== null} title={off ?? undefined} onClick={props.onRetry}>
              {t("flow.pictures.row.retry", { defaultValue: "Try again" })}
            </button>
          </div>
        ) : null}
        {locked && ownPicture ? <p className="muted-text">{locked}</p> : null}
        {props.notice}
      </div>
    </section>
  );
}
