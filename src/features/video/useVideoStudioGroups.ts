/**
 * What the Video Studio's two closed groups say about themselves (D0175): a one-line summary of the
 * values inside, how many differ from the model's defaults, and a Reset that puts those back. Only
 * settings the chosen model has are counted, so Reset never touches a control that is not shown.
 */
import { useTranslation } from "react-i18next";
import { summaryLine } from "../../components/studioSummary";
import { IMAGE_CACHE_STRATEGIES } from "../../constants";
import {
  DEFAULT_VIDEO_FPS,
  DEFAULT_VIDEO_NEGATIVE_PROMPT,
  DEFAULT_VIDEO_STEPS,
  recommendedGuidanceForRepo,
} from "../../hooks/videoStateDefaults";
import { EMPTY_LIP_SYNC } from "./lipSyncLogic";
import type { VideoStudioModel } from "./useVideoStudioModel";
import type { VideoStudioTabProps } from "./videoStudioProps";

export interface VideoStudioGroup {
  summary: string | undefined;
  changed: number;
  reset: () => void;
}

interface Entry {
  /** The control exists for this model on this computer. */
  shown: boolean;
  changed: boolean;
  /** What the closed group says about it; left out when there is nothing to say. */
  text?: string | false;
  reset: () => void;
}

function group(entries: Entry[], fallback?: string): VideoStudioGroup {
  const live = entries.filter((entry) => entry.shown);
  const changed = live.filter((entry) => entry.changed);
  return {
    summary: summaryLine(live.map((entry) => entry.text), fallback),
    changed: changed.length,
    reset: () => changed.forEach((entry) => entry.reset()),
  };
}

export function useVideoStudioGroups(p: VideoStudioTabProps, m: VideoStudioModel): { options: VideoStudioGroup; expert: VideoStudioGroup } {
  const { t } = useTranslation("studio");
  const variant = p.selectedVideoVariant;
  const labelValue = (label: string, value: string | number): string =>
    t("studioKit.summary.labelValue", { defaultValue: "{label} {value}", label, value });
  const onOff = (on: boolean): string =>
    on ? t("recommended.on", { defaultValue: "On" }) : t("recommended.off", { defaultValue: "Off" });

  const hasVocal = Boolean(variant?.lipSync && p.videoLipSync?.audioPath);
  const options = group([
    {
      shown: true,
      changed: p.videoFps !== DEFAULT_VIDEO_FPS,
      text: t("videoGallery.card.meta.fps", { defaultValue: "{fps} fps", fps: p.videoFps }),
      reset: () => p.onVideoFpsChange(DEFAULT_VIDEO_FPS),
    },
    {
      shown: true,
      changed: !p.videoUseRandomSeed,
      text: p.videoUseRandomSeed
        ? t("videoStudio.fields.randomSeed", { defaultValue: "Random seed" })
        : labelValue(t("videoStudio.fields.seed", { defaultValue: "Seed" }), p.videoSeedInput || "?"),
      reset: () => p.onVideoUseRandomSeedChange(true),
    },
    {
      shown: !m.fixedSampler,
      changed: p.videoNegativePrompt !== DEFAULT_VIDEO_NEGATIVE_PROMPT,
      text: p.videoNegativePrompt !== DEFAULT_VIDEO_NEGATIVE_PROMPT
        && t("studioKit.summary.negativeEdited", { defaultValue: "Negative prompt edited" }),
      reset: () => p.onVideoNegativePromptChange(DEFAULT_VIDEO_NEGATIVE_PROMPT),
    },
    {
      shown: Boolean(variant?.acceptsEndImage),
      changed: p.videoEndImage != null,
      text: p.videoEndImage != null && t("studioKit.summary.endImageSet", { defaultValue: "End image set" }),
      reset: () => p.onVideoEndImageChange(null),
    },
    {
      shown: Boolean(variant?.lipSync && p.videoLipSync && p.onVideoLipSyncChange),
      changed: hasVocal,
      text: hasVocal && t("videoStudio.groups.vocalSet", { defaultValue: "Vocal attached" }),
      reset: () => p.onVideoLipSyncChange?.(EMPTY_LIP_SYNC),
    },
  ]);

  const sampler = !m.fixedSampler;
  const defaultSteps = variant?.defaultSteps ?? DEFAULT_VIDEO_STEPS;
  const defaultGuidance = variant ? variant.cfgOverride ?? recommendedGuidanceForRepo(variant.repo) : null;
  const isLtxVideoRepo = variant?.repo === "Lightricks/LTX-Video";
  const stgShown = m.isMlxVideoVariant && !m.isLtx2DistilledVariant;
  const cacheLabel = t(`videoStudio.cacheStrategies.${p.videoCacheStrategy}.label`, {
    defaultValue: IMAGE_CACHE_STRATEGIES.find((strategy) => strategy.id === p.videoCacheStrategy)?.label ?? p.videoCacheStrategy,
  });
  const cacheChanged = p.videoCacheStrategy !== "none";
  const expert = group(
    [
      {
        shown: sampler,
        changed: cacheChanged || p.videoCacheRelL1Thresh != null,
        text: cacheChanged
          && labelValue(
            t("videoStudio.diffusionCache.label", { defaultValue: "Diffusion cache" }),
            p.videoCacheRelL1Thresh != null
              ? t("recommended.cacheValue", { defaultValue: "{name}, threshold {threshold}", name: cacheLabel, threshold: p.videoCacheRelL1Thresh })
              : cacheLabel,
          ),
        reset: () => {
          p.onVideoCacheStrategyChange("none");
          p.onVideoCacheRelL1ThreshChange(null);
        },
      },
      {
        shown: sampler,
        changed: !p.videoCfgDecay,
        text: !p.videoCfgDecay && labelValue(t("videoStudio.toggles.cfgDecay.label", { defaultValue: "CFG decay" }), onOff(false)),
        reset: () => p.onVideoCfgDecayChange(true),
      },
      {
        shown: stgShown,
        changed: p.videoStgScale !== 1,
        text: p.videoStgScale !== 1 && labelValue(t("videoStudio.stgScale.label", { defaultValue: "STG scale" }), p.videoStgScale),
        reset: () => p.onVideoStgScaleChange(1),
      },
      {
        shown: sampler,
        changed: p.videoPreviewVae,
        text: p.videoPreviewVae && labelValue(t("videoStudio.toggles.previewVae.label", { defaultValue: "Preview VAE" }), onOff(true)),
        reset: () => p.onVideoPreviewVaeChange(false),
      },
      {
        shown: m.showCudaControls,
        changed: p.videoFp8LayerwiseCasting,
        text: p.videoFp8LayerwiseCasting
          && labelValue(t("videoStudio.toggles.fp8Layerwise.label", { defaultValue: "FP8 layerwise (CUDA Ada+)" }), onOff(true)),
        reset: () => p.onVideoFp8LayerwiseCastingChange(false),
      },
      {
        shown: m.showNf4,
        changed: p.videoUseNf4,
        text: p.videoUseNf4 && labelValue(t("videoStudio.toggles.nf4.label", { defaultValue: "4-bit (NF4)" }), onOff(true)),
        reset: () => p.onVideoUseNf4Change(false),
      },
      {
        shown: isLtxVideoRepo,
        changed: p.videoEnableLtxRefiner,
        text: p.videoEnableLtxRefiner
          && labelValue(t("videoStudio.toggles.ltxRefiner.label", { defaultValue: "LTX two-stage spatial upscale" }), onOff(true)),
        reset: () => p.onVideoEnableLtxRefinerChange(false),
      },
      {
        shown: Boolean(m.fastPreviewSibling),
        changed: m.fastPreviewActive,
        text: m.fastPreviewActive && t("videoStudio.fastPreview.label", { defaultValue: "Fast preview" }),
        reset: () => p.onVideoFastPreviewChange(false),
      },
      {
        shown: !m.fixedSteps,
        changed: p.videoSteps !== defaultSteps,
        text: p.videoSteps !== defaultSteps && labelValue(t("videoStudio.fields.steps", { defaultValue: "Steps" }), p.videoSteps),
        reset: () => p.onVideoStepsChange(defaultSteps),
      },
      {
        shown: !m.fixedSteps && defaultGuidance != null,
        changed: defaultGuidance != null && p.videoGuidance !== defaultGuidance,
        text: defaultGuidance != null && p.videoGuidance !== defaultGuidance
          && labelValue(t("videoStudio.fields.guidance", { defaultValue: "Guidance" }), p.videoGuidance),
        reset: () => defaultGuidance != null && p.onVideoGuidanceChange(defaultGuidance),
      },
    ],
    t("disclosure.defaults", { defaultValue: "Model defaults" }),
  );

  return { options, expert };
}
