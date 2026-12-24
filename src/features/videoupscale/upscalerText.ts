/**
 * What the page calls an upscaler and says about it, in the page's language. The backend's own words (English) stand in
 * for a row this list does not know. Its speed line is sent only where the row runs on an NVIDIA card or a Mac as it says.
 */
import type { TFunction } from "i18next";
import type { VideoUpscaleModel } from "../../api/videoUpscale";

export interface UpscalerText {
  label: string;
  speed: string | null;
  notes: string | null;
}

export function upscalerText(model: Pick<VideoUpscaleModel, "id" | "label" | "speedNote" | "notes">, t: TFunction<"studio">): UpscalerText {
  const text = (() => {
    switch (model.id) {
      case "realesr-general-x4v3":
        return {
          label: t("videoUpscale.rows.fast.label", { defaultValue: "Fast" }),
          speed: t("videoUpscale.rows.fast.speed", { defaultValue: "Tens of frames a second on a recent NVIDIA card." }),
          notes: t("videoUpscale.rows.fast.notes", {
            defaultValue: "Good against blocks and noise. It smooths fine texture, and very noisy tape can shimmer.",
          }),
        };
      case "realesrgan-x4plus":
        return {
          label: t("videoUpscale.rows.strong.label", { defaultValue: "Fast, stronger clean-up" }),
          speed: t("videoUpscale.rows.strong.speed", { defaultValue: "A few frames a second on a recent NVIDIA card." }),
          notes: t("videoUpscale.rows.strong.notes", {
            defaultValue: "The strongest clean-up of heavily compressed video. It can look waxy, and fine texture can flicker.",
          }),
        };
      case "seedvr2-3b-mlx":
        return {
          label: t("videoUpscale.rows.mac.label", { defaultValue: "Best quality (slow, Mac)" }),
          speed: t("videoUpscale.rows.mac.speed", {
            defaultValue: "Slow: several seconds a frame, more at 4K, so an hour of tape takes days. Try a short part first.",
          }),
          notes: t("videoUpscale.rows.mac.notes", {
            defaultValue:
              "Rebuilds believable faces and texture where the fast ones only smooth. It invents detail, so a face or a caption can come out wrong, and fine texture can flicker.",
          }),
        };
      case "flashvsr-plus-turbo":
        return { label: t("videoUpscale.qualityTier.quality", { defaultValue: "Quality" }), speed: model.speedNote, notes: model.notes };
      default:
        return { label: model.label, speed: model.speedNote, notes: model.notes };
    }
  })();
  return { label: text.label, speed: model.speedNote ? text.speed ?? null : null, notes: text.notes ?? null };
}
