/**
 * What each way to make shots makes, in words (review of 2026-12-15: "More ways to make" gave no size, model or
 * time, and Make missing ran at full size while drafts ran at half size with nothing saying so). Pure, so the
 * sentences are unit-tested directly.
 */
import type { StoryboardTooLong } from "../../api/storyboard";
import { formatDuration } from "../../components/RunEstimateStrip";
import type { StoryboardSize } from "../../types";
import { sizeText } from "./qualityText";

export type TFn = (key: string, options: Record<string, unknown>) => string;

export interface PassWhat {
  stills: number;
  clips: number;
  imageModel: string | null | undefined;
  videoModel: string | null | undefined;
  stillSize: StoryboardSize | null | undefined;
  clipSize: StoryboardSize | null | undefined;
  seconds: number | null | undefined;
}

/** "8 stills with FLUX at 1920 x 1080; 8 clips with LTX at 1920 x 1080 · about 6 h 12 min". Null with nothing to make. */
export function passWhat(t: TFn, what: PassWhat): string | null {
  const parts: string[] = [];
  const model = (name: string | null | undefined) => name || t("runBar.what.noModel", { defaultValue: "no model installed" });
  if (what.stills > 0) {
    parts.push(t("runBar.what.stills", {
      defaultValue: "{n, plural, one {# still} other {# stills}} with {model} at {size}",
      n: what.stills,
      model: model(what.imageModel),
      size: what.stillSize ? sizeText(what.stillSize) : "?",
    }));
  }
  if (what.clips > 0) {
    parts.push(t("runBar.what.clips", {
      defaultValue: "{n, plural, one {# clip} other {# clips}} with {model} at {size}",
      n: what.clips,
      model: model(what.videoModel),
      size: what.clipSize ? sizeText(what.clipSize) : "?",
    }));
  }
  if (parts.length === 0) return null;
  const time = what.seconds != null
    ? t("runBar.what.time", { defaultValue: "about {time}", time: formatDuration(t, what.seconds) })
    : t("runBar.what.noTime", { defaultValue: "time not known yet" });
  return `${parts.join("; ")} · ${time}`;
}

/** The clips that will not fit this computer's memory at the film's size, and the longest that does. */
export function tooLongText(t: TFn, tooLong: StoryboardTooLong): string {
  const size = sizeText(tooLong);
  const shots = tooLong.shots.join(", ");
  return tooLong.longest != null
    ? t("runBar.tooLong.some", {
        defaultValue: "{n, plural, one {Shot {shots} is too long} other {Shots {shots} are too long}} to make at {size} on this computer: the longest clip that fits is {longest} s.",
        n: tooLong.shots.length,
        shots,
        size,
        longest: tooLong.longest,
      })
    : t("runBar.tooLong.none", {
        defaultValue: "{n, plural, one {Shot {shots} does not fit} other {Shots {shots} do not fit}} at {size} on this computer at any length: choose a smaller size in the project's settings.",
        n: tooLong.shots.length,
        shots,
        size,
      });
}
