/**
 * "What it takes" on Overview: how long the pictures, the clips (draft and full size) and the music take, each line
 * marked Measured (from this project's takes on this computer) or Estimated, with the totals. Built by
 * `overviewLogic.timeRows` from `useFilmTimes`.
 */
import { useTranslation } from "react-i18next";
import { waitingBothText, waitingStatus, waitingText } from "../../WaitingModelHelp";
import { useSdcppCheck } from "../../../../hooks/useSdcppInstall";
import { formatDuration } from "../../../../components/RunEstimateStrip";
import { lengthText, nothingToMake, timeTotals, type TimeFigure, type TimeRow } from "./overviewLogic";

type TFn = (key: string, options: Record<string, unknown>) => string;

export interface TimeTableProps {
  rows: TimeRow[];
  draftSize: { width: number; height: number } | null;
  fullSize: { width: number; height: number };
  musicModel: string | null;
  /** No shot and no length yet: the clips and the music wait for a length instead of reading "0 s" and "10 s" (B1533 m13). */
  noLength?: boolean;
  /** The times are still being worked out. */
  loading?: boolean;
  /** No shot is written yet: how many the times are for. */
  planned?: number;
  /** Style or cast pictures are still to be made (`filmPrice.referencesLeft`). */
  referencesLeft?: boolean;
}

export function TimeTable({ rows, draftSize, fullSize, musicModel, noLength = false, loading = false, planned, referencesLeft = false }: TimeTableProps) {
  const { t } = useTranslation("studio");
  const tf = t as unknown as TFn;
  const totals = timeTotals(rows);
  const waiting = [...new Map(rows.flatMap(({ figure }) => (figure.waiting ? [[figure.waiting.id, figure.waiting]] : []))).values()];
  const forSdcpp = waiting.find((model) => model.engineMissing?.engine === "sdcpp");
  const check = useSdcppCheck(forSdcpp?.engineMissing, forSdcpp?.id);
  const music = rows.find((row) => row.id === "music")!.figure;
  const musicEstimated = musicModel !== "none" && !nothingToMake(music) && !music.measured;

  const what = (row: TimeRow): string => {
    if (noLength && row.id !== "pictures" && !nothingToMake(row.figure)) {
      return t("flow.overview.time.noLength", { defaultValue: "Once the film has a length" });
    }
    switch (row.id) {
      case "pictures":
        return t("flow.overview.time.picturesWhat", { defaultValue: "{n, plural, one {# picture} other {# pictures}}, one a shot", n: row.count });
      case "draftClips":
        return draftSize
          ? t("flow.overview.time.draftWhat", { defaultValue: "{length} of draft clips, {width} × {height}", length: lengthText(tf, row.count), width: draftSize.width, height: draftSize.height })
          : t("flow.overview.time.draftWhatPlain", { defaultValue: "{length} of draft clips", length: lengthText(tf, row.count) });
      case "fullClips":
        return t("flow.overview.time.fullWhat", { defaultValue: "{length} of clips at full size, {width} × {height}", length: lengthText(tf, row.count), width: fullSize.width, height: fullSize.height });
      default:
        return row.figure.why === "none"
          ? t("flow.overview.time.noMusic", { defaultValue: "No music, as chosen" })
          : row.figure.why === "song"
          ? t("flow.overview.time.songMusic", { defaultValue: "The attached song: nothing to make" })
          : t("flow.overview.time.musicWhat", { defaultValue: "{length} of music, faded out at the end", length: lengthText(tf, row.count) });
    }
  };
  const label = (row: TimeRow): string => ({
    pictures: t("flow.overview.time.pictures", { defaultValue: "Pictures" }),
    draftClips: t("flow.overview.time.draftClips", { defaultValue: "Draft clips" }),
    fullClips: t("flow.overview.time.fullClips", { defaultValue: "Full-size clips" }),
    music: t("flow.overview.time.music", { defaultValue: "Music" }),
  })[row.id];
  const time = (figure: TimeFigure): string => {
    if (nothingToMake(figure)) return "-";
    if (figure.seconds == null) {
      return figure.why === "no-model"
        ? t("flow.overview.time.noModel", { defaultValue: "Not known: no model installed" })
        : t("flow.overview.time.unknown", { defaultValue: "Not known yet" });
    }
    if (figure.seconds === 0) return "-";
    const text = formatDuration(tf, figure.seconds);
    return figure.partial ? t("flow.overview.time.atLeast", { defaultValue: "at least {time}", time: text }) : text;
  };
  const badge = (figure: TimeFigure) => (!figure.seconds || nothingToMake(figure) ? null : figure.measured ? (
    <span className="badge success">{t("flow.overview.time.measured", { defaultValue: "Measured" })}</span>
  ) : (
    <span className="badge muted">{t("flow.overview.time.estimated", { defaultValue: "Estimated" })}</span>
  ));

  // Nothing known yet (a new film, or no model installed): one sentence instead of a table of "Not known" (STUDIO-7).
  const known = rows.some((row) => row.figure.seconds != null && !nothingToMake(row.figure));
  if (!known) {
    const noModel = rows.some((row) => row.figure.why === "no-model");
    const onlyMusic = rows.every((row) => row.figure.why !== "no-model" || row.id === "music");
    const waitTimes = t("flow.overview.time.waitTimes", { defaultValue: "Not known yet. The times show here once the models are timed or estimated." });
    return (
      <section className="flow-card" aria-labelledby="flow-overview-time">
        <div className="flow-card__head">
          <h3 id="flow-overview-time">{t("flow.overview.time.title", { defaultValue: "What it takes" })}</h3>
        </div>
        <p className="muted-text" data-testid="time-unknown">
          {noLength
            ? t("flow.overview.time.waitLength", { defaultValue: "The times show here once the film has a length." })
            : loading
            ? t("flow.overview.time.pricing", { defaultValue: "Working it out…" })
            : noModel
              ? check ? waitTimes : waiting.length ? (waiting.length === 2 && waitingBothText(waiting[0], waiting[1])) || waiting.map(waitingText).join(" ") : onlyMusic ? waitTimes : t("flow.overview.time.waitModel", { defaultValue: "Not known yet: no picture or clip model is installed. The times show here once one is." })
              : waitTimes}
        </p>
      </section>
    );
  }

  return (
    <section className="flow-card" aria-labelledby="flow-overview-time">
      <div className="flow-card__head">
        <h3 id="flow-overview-time">{t("flow.overview.time.title", { defaultValue: "What it takes" })}</h3>
      </div>
      <table className="flow-time-table">
        <tbody>
          {rows.map((row) => (
            <tr key={row.id} data-row={row.id}>
              <th scope="row">{label(row)}</th>
              <td>{what(row)}</td>
              <td className="flow-time-table__t">{row.figure.waiting ? waitingStatus(row.figure.waiting, row.figure.waiting.engineMissing?.engine === "sdcpp" ? check : null) : time(row.figure)}</td>
              <td>{badge(row.figure)}</td>
            </tr>
          ))}
          <tr className="flow-time-table__total" data-row="total-draft">
            <th scope="row">{t("flow.overview.time.all", { defaultValue: "All of it" })}</th>
            <td>{t("flow.overview.time.withDrafts", { defaultValue: "With draft clips" })}</td>
            <td className="flow-time-table__t">{time(totals.draft)}</td>
            <td>{badge(totals.draft)}</td>
          </tr>
          <tr data-row="total-full">
            <th scope="row">{t("flow.overview.time.allFull", { defaultValue: "At full size" })}</th>
            <td>{t("flow.overview.time.withFull", { defaultValue: "With full-size clips instead" })}</td>
            <td className="flow-time-table__t">{time(totals.full)}</td>
            <td>{badge(totals.full)}</td>
          </tr>
        </tbody>
      </table>
      {planned ? (
        <p className="muted-text">
          {t("flow.overview.time.planned", { defaultValue: "No shot is written yet: the times are for {n, plural, one {# planned shot} other {# planned shots}}.", n: planned })}
        </p>
      ) : null}
      {referencesLeft ? <p className="muted-text">{t("flow.pictures.referencesOnTop", { defaultValue: "Style and cast pictures still to make come on top." })}</p> : null}
      <p className="muted-text">
        {t("flow.overview.time.note", { defaultValue: "Measured: from the takes this project already made on this computer. Estimated: worked out, not yet timed here." })}
        {musicEstimated ? ` ${t("flow.overview.time.musicNote", { defaultValue: "Music times come from the model's own figures." })}` : ""}
      </p>
    </section>
  );
}
