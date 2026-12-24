/**
 * The Upscale tab's video field: a path typed or picked with Browse (or handed over from the Video Gallery), the
 * Gallery clip's preview, and one line with what the probe read (size, frame rate, length, sound).
 */
import { useState } from "react";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import type { VideoUpscaleProbe } from "../../api/videoUpscale";
import { durationText, fileNameOf, fpsText, type VideoSize } from "./upscaleLogic";
import type { UpscaleSource } from "./upscaleSource";

const VIDEO_EXTENSIONS = ["mp4", "mov", "m4v", "webm", "mkv", "avi", "mpg", "mpeg", "ts", "m2ts"];

export interface UpscaleSourceFieldProps {
  pathInput: string;
  onPathInput: (value: string) => void;
  source: UpscaleSource | null;
  /** A new path was typed (on blur) or picked. */
  onChoose: (path: string) => void;
  /** A Gallery clip's playable URL, for the preview. */
  previewUrl: string | null;
  onPreviewSize: (size: VideoSize) => void;
  sourceSize: VideoSize | null;
  probe: VideoUpscaleProbe | null;
  probing: boolean;
  probeError: string | null;
}

/** Why the chosen file cannot be used: the two common reasons in the page's language, any other in the backend's words. */
export function sourceProblem(error: string, name: string, t: TFunction<"studio">): string {
  if (error.startsWith("File not found: ")) return t("videoUpscale.again.notFound", { name, defaultValue: "{name} was not found. Check the path." });
  if (/^Could not read .+ as a video\.$/.test(error)) {
    return t("videoUpscale.again.notAVideo", { name, defaultValue: "{name} could not be read as a video." });
  }
  return error;
}

export function UpscaleSourceField({
  pathInput, onPathInput, source, onChoose, previewUrl, onPreviewSize, sourceSize, probe, probing, probeError,
}: UpscaleSourceFieldProps) {
  const { t } = useTranslation("studio");
  const [pickError, setPickError] = useState<string | null>(null);

  const browse = async () => {
    setPickError(null);
    try {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const selected = await open({
        multiple: false,
        title: t("videoUpscale.source.browseTitle", { defaultValue: "Choose a video to upscale" }),
        filters: [{ name: t("videoUpscale.source.filterName", { defaultValue: "Videos" }), extensions: VIDEO_EXTENSIONS }],
      });
      if (typeof selected === "string" && selected) onChoose(selected);
    } catch {
      setPickError(t("videoUpscale.source.browseFailed", {
        defaultValue: "The file picker is not available here. Paste the full path of the video instead.",
      }));
    }
  };

  return (
    <div className="control-stack">
      <span className="eyebrow">{t("videoUpscale.source.label", { defaultValue: "Video" })}</span>
      <div className="video-upscale-path-row">
        <input
          className="text-input"
          type="text"
          value={pathInput}
          placeholder={t("videoUpscale.source.placeholder", { defaultValue: "Full path of a video file on this computer" })}
          aria-label={t("videoUpscale.source.label", { defaultValue: "Video" })}
          onChange={(event) => onPathInput(event.target.value)}
          onBlur={() => {
            if (pathInput.trim() !== (source?.path ?? "")) onChoose(pathInput);
          }}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.nativeEvent.isComposing) onChoose(pathInput);
          }}
        />
        <button type="button" className="secondary-button" onClick={() => void browse()}>
          {t("videoUpscale.source.browse", { defaultValue: "Browse…" })}
        </button>
      </div>
      <p className="muted-text">
        {t("videoUpscale.source.hint", {
          defaultValue: "Or use Upscale this on a clip in the Video Gallery. The new video is saved in your video folder, under upscaled.",
        })}
      </p>
      {pickError ? <p className="error-text">{pickError}</p> : null}
      {previewUrl ? (
        <video
          className="video-upscale-preview"
          src={previewUrl}
          preload="metadata"
          muted
          playsInline
          controls
          onLoadedMetadata={(event) => {
            const video = event.currentTarget;
            if (video.videoWidth > 0 && video.videoHeight > 0) onPreviewSize({ width: video.videoWidth, height: video.videoHeight });
          }}
        />
      ) : null}
      {source ? (
        <p className="muted-text" title={source.path}>
          {probe
            ? t("videoUpscale.probe.line", {
                defaultValue: "{name}: {width} × {height}, {fps} frames a second, {duration}, {audio}",
                name: fileNameOf(source.path), width: probe.width, height: probe.height, fps: fpsText(probe.fps),
                duration: durationText(probe.durationSeconds),
                audio: probe.hasAudio
                  ? t("videoUpscale.probe.withSound", { defaultValue: "with sound" })
                  : t("videoUpscale.probe.noSound", { defaultValue: "no sound" }),
              })
            : sourceSize
              ? t("videoUpscale.source.chosenSized", {
                  defaultValue: "{name}, {width} × {height}",
                  name: fileNameOf(source.path), width: sourceSize.width, height: sourceSize.height,
                })
              : fileNameOf(source.path)}
          {probing ? ` ${t("videoUpscale.probe.reading", { defaultValue: "Reading the video…" })}` : ""}
        </p>
      ) : null}
      {probeError ? (
        <>
          <p className="error-text">{sourceProblem(probeError, fileNameOf(source?.path ?? pathInput), t)}</p>
          <div className="button-row">
            <button type="button" className="secondary-button small-button" onClick={() => onChoose(pathInput)}>
              {t("videoUpscale.again.readAgain", { defaultValue: "Read it again" })}
            </button>
          </div>
        </>
      ) : null}
    </div>
  );
}
