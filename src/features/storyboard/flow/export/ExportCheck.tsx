/**
 * "Check" on the Export step (studio flow, WP7): one list, each line marked Stops the export, Worth fixing, Fine or For
 * your information, with at most one fix on the line ("Go to Shots", "Open shot 3", "Make 5 at full size"). Built by
 * `exportCheckLogic.checkList`. The lines that stop the export or are worth fixing always show; the fine ones and the
 * ones for your information sit under a closed "Details" group whose summary counts them, open or closed as last left
 * in this session.
 */
import { useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { Disclosure } from "../../../../components/Disclosure";
import { formatDuration } from "../../../../components/RunEstimateStrip";
import type { StoryboardProject } from "../../../../types";
import type { LocalLine, ReadinessFix } from "../../exportReadiness";
import { useStageNames } from "../../guide/StageRail";
import { Icon, type IconName } from "../overview/icons";
import { lengthText } from "../overview/overviewLogic";
import { nameList } from "../shots/uncastLogic";
import { linesLateText } from "../../voices/linesLate";
import type { CheckLevel, CheckLine, FilmText, FlowLine } from "./exportCheckLogic";
import "../overview/overview.css";
import "./export.css";

type TFn = (key: string, options: Record<string, unknown>) => string;

export interface ExportCheckProps {
  project: Pick<StoryboardProject, "shots">;
  lines: CheckLine[];
  /** The Rough cut button, beside the title. */
  actions?: ReactNode;
  /** FFmpeg is not installed: the export cannot run until it is. */
  videoToolsMissing?: boolean;
  /** The time to make the draft-size clips again at full size; null while not known. */
  fullTime: { seconds: number; measured: boolean } | null;
  /** The same for the clips made when the film was smaller. */
  smallerTime?: { seconds: number; measured: boolean } | null;
  busy: boolean;
  onFix: (fix: ReadinessFix) => void;
  /** B1581: takes the song's words out of the spoken lines (their voices and the ambience too) and puts the song's
   *  cut back; without it that line has no button. */
  onSongLinesOut?: () => void;
  onMakeFull: (shotIds: string[]) => void;
}

const MARK: Record<CheckLevel, IconName> = { stop: "stop", warn: "warn", ok: "ok", info: "info" };

const DETAILS_KEY = "chaos.storyboard.exportCheck.details";

function detailsOpen(): boolean {
  try {
    return typeof sessionStorage !== "undefined" && sessionStorage.getItem(DETAILS_KEY) === "1";
  } catch {
    return false;
  }
}

function rememberDetails(open: boolean): void {
  try {
    sessionStorage.setItem(DETAILS_KEY, open ? "1" : "0");
  } catch {
    // No storage (private mode, a preview): the group just starts closed next time.
  }
}

function LocalText({ line }: { line: LocalLine }) {
  const { t } = useTranslation("studio");
  switch (line.id) {
    case "upscale":
      return (
        <>
          {line.method === "fast"
            ? t("exportCheck.line.upscaleSharp", { defaultValue: "It is scaled up to {size} at the end with the AI upscaler.", size: line.size })
            : t("exportTab.line.upscale", { defaultValue: "It is scaled up to {size} at the end: more pixels, not more detail.", size: line.size })}
        </>
      );
    case "loudness":
      return (
        <>
          {line.lufs != null
            ? t("exportTab.line.loudness", { defaultValue: "The sound is levelled to {lufs} LUFS.", lufs: line.lufs })
            : t("exportTab.line.loudnessOff", { defaultValue: "The sound is left as mixed (no loudness target)." })}
        </>
      );
    case "colour": {
      const match = {
        off: null,
        light: t("colourFinish.match.light", { defaultValue: "Light" }),
        medium: t("colourFinish.match.medium", { defaultValue: "Medium" }),
        strong: t("colourFinish.match.strong", { defaultValue: "Strong" }),
      }[line.match];
      const look = {
        none: null,
        warm: t("colourFinish.look.warm", { defaultValue: "Warm" }),
        cool: t("colourFinish.look.cool", { defaultValue: "Cool" }),
        film: t("colourFinish.look.film", { defaultValue: "Soft film" }),
        vivid: t("colourFinish.look.vivid", { defaultValue: "Vivid" }),
      }[line.look];
      const grain = { off: null, fine: t("colourFinish.grain.fine", { defaultValue: "Fine" }), medium: t("colourFinish.grain.medium", { defaultValue: "More" }) }[line.grain];
      const parts = [
        match ? t("exportCheck.line.colourMatch", { defaultValue: "each shot matched to its scene ({strength})", strength: match }) : t("exportCheck.line.colourNoMatch", { defaultValue: "no matching" }),
        look ? t("exportCheck.line.colourGrade", { defaultValue: "grade {grade}", grade: look }) : null,
        grain ? t("exportCheck.line.colourGrain", { defaultValue: "grain {grain}", grain }) : null,
      ].filter(Boolean).join(", ");
      return <>{t("exportCheck.line.colour", { defaultValue: "Colour: {parts}.", parts })}</>;
    }
    case "captions":
      if (line.count === 0) return <>{t("exportTab.line.noCaptions", { defaultValue: "No captions." })}</>;
      return (
        <>
          {line.how === "srt+burn"
            ? t("exportTab.line.captionsBoth", { defaultValue: "{n, plural, one {# caption} other {# captions}}, burnt in and written as an SRT file.", n: line.count })
            : line.how === "srt"
              ? t("exportTab.line.captionsSrt", { defaultValue: "{n, plural, one {# caption} other {# captions}}, written as an SRT file.", n: line.count })
              : line.how === "burn"
                ? t("exportTab.line.captionsBurn", { defaultValue: "{n, plural, one {# caption} other {# captions}}, burnt into the picture.", n: line.count })
                : t("exportTab.line.captionsUnused", { defaultValue: "{n, plural, one {# caption} other {# captions}} not exported: tick SRT file or Burn in below.", n: line.count })}
        </>
      );
    case "aiTag":
      return (
        <>
          {line.cloned
            ? t("exportTab.line.cloned", { defaultValue: "A cloned voice is used, so the AI tag is always written." })
            : line.on
              ? t("exportTab.line.aiTagOn", { defaultValue: "A machine-readable AI tag is written into the file." })
              : line.own
                ? t("ownFilm.noTag", { defaultValue: "Nothing in this film was generated, so no AI tag is written." })
                : t("exportTab.line.aiTagOff", { defaultValue: "No AI tag is written." })}
        </>
      );
    default:
      return <>{t("exportTab.line.preview", { defaultValue: "The preview is out of date (that does not stop an export)." })}</>;
  }
}

/** "Full size takes about 6 min (measured)." after a line, once it is known. */
function fullSizeTime(t: TFn, time: ExportCheckProps["fullTime"]): string {
  if (!time) return "";
  const words = { time: formatDuration(t, time.seconds) };
  return ` ${time.measured
    ? t("flow.export.line.fullTimeMeasured", { defaultValue: "Full size takes about {time} (measured).", ...words })
    : t("flow.export.line.fullTimeEstimated", { defaultValue: "Full size takes about {time} (estimated).", ...words })}`;
}

function FlowText({ line, fullTime, smallerTime }: { line: FlowLine } & Required<Pick<ExportCheckProps, "fullTime" | "smallerTime">>) {
  const { t, i18n } = useTranslation("studio");
  const tf = t as unknown as TFn;
  switch (line.id) {
    case "clips-ok":
      return <>{t("flow.export.line.clipsOk", { defaultValue: "{n, plural, one {The shot has a clip.} other {All # shots have a clip.}}", n: line.n })}</>;
    case "full-size":
      return <>{t("flow.export.line.fullSize", { defaultValue: "Every clip is full size, {width} × {height}.", width: line.width, height: line.height })}</>;
    case "drafts":
      return (
        <>
          {t("flow.export.line.drafts", {
            defaultValue: "{n, plural, one {# shot is a draft} other {# shots are drafts}} ({width} × {height}). Make them at full size, or export as they are.",
            n: line.shotIds.length,
            width: line.width,
            height: line.height,
          })}
          {fullSizeTime(tf, fullTime)}
        </>
      );
    case "smaller":
      return (
        <>
          {t("flow.export.line.smaller", {
            defaultValue: "{n, plural, one {# clip was} other {# clips were}} made at {sizes}, before the film was set to {width} × {height}. Make them at full size, or export as they are.",
            n: line.shotIds.length,
            sizes: line.sizes.join(", "),
            width: line.width,
            height: line.height,
          })}
          {fullSizeTime(tf, smallerTime)}
        </>
      );
    case "length": {
      const cards = line.cards > 0
        ? ` ${t("flow.export.line.lengthCards", { defaultValue: "Title and end cards add {length}.", length: lengthText(tf, line.cards) })}`
        : "";
      if (line.leftOut > 0) {
        return <>{t("flow.export.line.lengthPart", {
          defaultValue: "The film runs {length} of the {planned} planned; {target} was asked. {n, plural, one {# shot has no clip yet and is left out.} other {# shots have no clip yet and are left out.}}",
          length: lengthText(tf, line.seconds), planned: lengthText(tf, line.planned), target: lengthText(tf, line.target), n: line.leftOut,
        })}{cards}</>;
      }
      return Math.abs(line.seconds - line.target) <= 1
        ? <>{t("flow.export.line.lengthOk", { defaultValue: "The film runs {length}, as asked.", length: lengthText(tf, line.seconds) })}{cards}</>
        : <>{t("flow.export.line.lengthOff", { defaultValue: "The film runs {length}; {target} was asked.", length: lengthText(tf, line.seconds), target: lengthText(tf, line.target) })}{cards}</>;
    }
    case "style":
      return (
        <>
          {line.state === "picked" && line.uploaded > 0
            ? t("filmSteps.check.stylePickedUploads", {
              defaultValue: "The pictures made here follow the picked style; {n, plural, one {# picture of your own keeps its own look.} other {# pictures of your own keep their own look.}}",
              n: line.uploaded,
            })
            : line.state === "picked"
            ? t("filmSteps.check.stylePicked", { defaultValue: "Every picture follows the picked style." })
            : line.state === "skipped"
              ? t("flow.export.line.styleSkipped", { defaultValue: "No style picture, as chosen." })
              : t("flow.export.line.styleMissing", { defaultValue: "No style picture is picked, so the shots may not look like one film." })}
        </>
      );
    case "uncast":
      return (
        <>
          {t("flow.export.line.uncast", {
            defaultValue: "{names} {count, plural, one {is named in {n, plural, one {# shot} other {# shots}} and is not in the cast} other {are named in {n, plural, one {# shot} other {# shots}} and are not in the cast}}, so a face can change from shot to shot.",
            names: nameList(line.names, i18n.language),
            count: line.names.length,
            n: line.shotIds.length,
          })}
        </>
      );
    case "fontLetters":
    case "fontOrder": {
      const names: Record<FilmText, string> = {
        title: t("filmSteps.check.titleCard", { defaultValue: "the title card" }),
        end: t("filmSteps.check.endCard", { defaultValue: "the end card" }),
        captions: t("filmSteps.check.captions", { defaultValue: "the captions" }),
      };
      const where = nameList(line.parts.map((part) => names[part]), i18n.language);
      return line.id === "fontLetters"
        ? <>{t("filmSteps.check.fontLetters", {
          defaultValue: "No font on this computer has these letters of {where}: {letters}. They come out as empty boxes in the film.",
          where, letters: line.letters,
        })}</>
        : <>{t("filmSteps.check.fontOrder", {
          defaultValue: "The video tools in use cannot set the script of {where}: its letters may come out unjoined or in the wrong order. Video tools from Settings > Accelerators set it right.",
          where,
        })}</>;
    }
    case "cast": {
      const name = line.name || t("flow.export.line.unnamed", { defaultValue: "Unnamed character" });
      if (!line.inShots) return <>{t("flow.export.line.castInNoShot", { defaultValue: "{name} is in none of the shots.", name })}</>;
      return line.picked
        ? <>{t("flow.export.line.castOk", { defaultValue: "{name}: a picked picture, so the look holds in every shot.", name })}</>
        : <>{t("flow.export.line.castMissing", { defaultValue: "{name}: no picture picked, so the look can change between shots.", name })}</>;
    }
    case "endTitle":
      return line.text
        ? <>{t("flow.export.line.endTitle", { defaultValue: "The title shows at the end: {text}.", text: line.text })}</>
        : <>{t("flow.export.line.noEndTitle", { defaultValue: "No title at the end." })}</>;
    case "noTitle":
      return line.text !== null
        ? <>{t("flow.export.line.noTitleOn", { defaultValue: "A title card shows \"{text}\", which says what the film is, not its title. Name the film on Overview.", text: line.text })}</>
        : <>{t("flow.export.line.noTitle", { defaultValue: "The brief asks for a title card, and the film has no title yet, so the card is left out. Name the film on Overview." })}</>;
    case "linesLate":
      return <>{linesLateText(tf, line)}</>;
    case "silentLines":
      return (
        <>
          {t("flow.export.line.silentLines", {
            defaultValue: "{n, plural, one {# line has no voice, so it is silent in the film.} other {# lines have no voice, so they are silent in the film.}}",
            n: line.n,
          })}
        </>
      );
    case "noPicture":
      return (
        <>
          {t("flow.export.line.noPicture", {
            defaultValue: "{n, plural, one {Shot {shots} has a clip made from words alone, with no shot picture,} other {Shots {shots} have clips made from words alone, with no shot picture,}} so the cast and style pictures were not used there: faces and places can change. Make their pictures, then their clips again.",
            n: line.numbers.length,
            shots: line.numbers.join(", "),
          })}
        </>
      );
    case "unsurePictures":
      return (
        <>
          {t("flow.export.line.unsurePictures", {
            defaultValue: "{n, plural, one {The picture of shot {shots} may not match its words or the picture model.} other {The pictures of shots {shots} may not match their words or the picture model.}} On Pictures, make a new one or keep it.",
            n: line.numbers.length,
            shots: line.numbers.join(", "),
          })}
        </>
      );
    case "unheard":
      return (
        <>
          {t("flow.export.line.unheard", {
            defaultValue: "{n, plural, one {Shot {shots} may not say its lines:} other {Shots {shots} may not say their lines:}} the clip was made twice and its words were still not heard right. On Clips, speak them with a voice instead or remake the clip.",
            n: line.numbers.length,
            shots: line.numbers.join(", "),
          })}
        </>
      );
    case "clipSound":
      return line.on
        ? <>{t("flow.export.line.clipSoundOn", { defaultValue: "The clips keep their own sound." })}</>
        : <>{t("flow.export.line.clipSoundOff", { defaultValue: "The clips' own sound is off." })}</>;
    default:
      return (
        <>
          {line.state === "music-in"
            ? t("flow.export.line.musicIn", { defaultValue: "The music is in." })
            : line.state === "song-in"
              ? t("flow.export.line.songIn", { defaultValue: "The song is in." })
              : line.state === "no-music"
                ? t("flow.export.line.noMusic", { defaultValue: "No music, as chosen." })
                : t("flow.export.line.noMusicYet", { defaultValue: "No music yet." })}
        </>
      );
  }
}

export function ExportCheck({ project, lines, actions, videoToolsMissing = false, fullTime, smallerTime = null, busy, onFix, onMakeFull, onSongLinesOut }: ExportCheckProps) {
  const { t } = useTranslation("studio");
  const { names } = useStageNames();
  const stops = lines.some((line) => line.level === "stop");
  const levelWord: Record<CheckLevel, string> = {
    stop: t("flow.export.level.stop", { defaultValue: "Stops the export:" }),
    warn: t("flow.export.level.warn", { defaultValue: "Worth fixing:" }),
    ok: t("flow.export.level.ok", { defaultValue: "Fine:" }),
    info: t("flow.export.level.info", { defaultValue: "For your information:" }),
  };

  const fixLabel = (fix: ReadinessFix): string => {
    if (fix.kind === "shot" && fix.shotId) {
      const index = project.shots.findIndex((shot) => shot.id === fix.shotId);
      if (index >= 0) return t("exportCheck.fix.shot", { defaultValue: "Open shot {n}", n: index + 1 });
    }
    const step = fix.tab === "editor" ? t("projectShell.tab.editor", { defaultValue: "Editor" }) : names[fix.tab as keyof typeof names] ?? fix.tab;
    return t("flow.export.goTo", { defaultValue: "Go to {step}", step });
  };

  const [open, setOpen] = useState(detailsOpen);
  const needsLook = (line: CheckLine) => line.level === "stop" || line.level === "warn";
  const attention = lines.filter(needsLook);
  const rest = lines.filter((line) => !needsLook(line));
  const fine = rest.filter((line) => line.level === "ok").length;
  const notes = rest.length - fine;

  const row = (line: CheckLine, index: number) => {
    const small = line.source === "flow" && (line.line.id === "drafts" || line.line.id === "smaller") ? line.line.shotIds : null;
    const key = line.source === "guide" ? `g-${line.code}-${index}` : line.source === "flow" ? `f-${line.line.id}-${index}` : `l-${line.local.id}`;
    const code = line.source === "guide" ? line.code : line.source === "flow" ? line.line.id : line.local.id;
    return (
      <li key={key} className={`flow-check flow-check--${line.level}`} data-level={line.level} data-code={code}>
        <Icon name={MARK[line.level]} />
        <span className="flow-check__text">
          <span className="sr-only">{levelWord[line.level]} </span>
          {line.source === "guide" ? line.message : line.source === "flow" ? <FlowText line={line.line} fullTime={fullTime} smallerTime={smallerTime} /> : <LocalText line={line.local} />}
        </span>
        <span className="flow-check__fix">
          {small ? (
            <button type="button" data-starts-work="" className="secondary-button" disabled={busy} onClick={() => onMakeFull(small)}>
              {t("flow.export.makeFull", { defaultValue: "Make {n} at full size", n: small.length })}
            </button>
          ) : line.source === "guide" && line.code === "song-lines" && onSongLinesOut ? (
            <button type="button" className="secondary-button" disabled={busy} onClick={onSongLinesOut}>
              {t("flow.export.songLinesOut", { defaultValue: "Back to the song alone" })}
            </button>
          ) : line.fix ? (
            <button type="button" className="secondary-button" onClick={() => line.fix && onFix(line.fix)}>{fixLabel(line.fix)}</button>
          ) : null}
        </span>
      </li>
    );
  };

  return (
    <section className="flow-card export-check" aria-labelledby="flow-export-check">
      <div className="flow-card__head">
        <h3 id="flow-export-check">{t("flow.export.check.title", { defaultValue: "Check" })}</h3>
        <span className="muted-text" role="status">
          {stops
            ? t("flow.export.check.stops", { defaultValue: "Fix the lines marked Stops the export first." })
            : videoToolsMissing
              ? t("exportCheck.stopsVideoTools", { defaultValue: "The video tools are not installed yet: install them below, then the export can run." })
              : t("exportCheck.stopsNone", { defaultValue: "Nothing stops the export." })}
        </span>
        {actions}
      </div>
      {attention.length ? <ul className="flow-check-list">{attention.map(row)}</ul> : null}
      {rest.length ? (
        <Disclosure
          id="export-check-details"
          title={t("flow.export.check.details", { defaultValue: "Details" })}
          summary={[
            fine ? t("flow.export.check.fine", { defaultValue: "{n, plural, one {# check is fine} other {# checks are fine}}", n: fine }) : null,
            notes ? t("flow.export.check.notes", { defaultValue: "{n, plural, one {# note} other {# notes}}", n: notes }) : null,
          ].filter(Boolean).join(" · ")}
          open={open}
          onToggle={(next) => { setOpen(next); rememberDetails(next); }}
        >
          <ul className="flow-check-list flow-check-list--compact">{rest.map(row)}</ul>
        </Disclosure>
      ) : null}
    </section>
  );
}
