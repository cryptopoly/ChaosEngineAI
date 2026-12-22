import type { ImageModelFamily, ImageModelVariant } from "../../../types";

/** An engine the catalogue marks as missing: one the app cannot install, and one it can. */
export const SDCPP_MISSING = {
  engine: "sdcpp", name: "stable-diffusion.cpp", installable: false, downloadGb: null, message: "Needs stable-diffusion.cpp.",
};
export const MFLUX_MISSING = { engine: "mflux", name: "mflux", installable: true, downloadGb: 1.3, message: "Needs mflux." };
export const LTX2_MISSING = { engine: "ltx2-mlx", name: "LTX-2.3 MLX", installable: true, downloadGb: 1, message: "Needs LTX-2.3 MLX." };

export function makeImageVariant(overrides: Partial<ImageModelVariant> = {}): ImageModelVariant {
  return {
    id: "black-forest-labs/FLUX.1-schnell",
    familyId: "flux-fast",
    name: "FLUX.1 Schnell",
    provider: "Black Forest Labs",
    repo: "black-forest-labs/FLUX.1-schnell",
    link: "https://huggingface.co/black-forest-labs/FLUX.1-schnell",
    runtime: "diffusers",
    styleTags: ["fast", "general"],
    taskSupport: ["txt2img"],
    sizeGb: 23.8,
    recommendedResolution: "1024x1024",
    note: "Four-step distilled FLUX.",
    availableLocally: false,
    hasLocalData: false,
    estimatedGenerationSeconds: 8,
    releaseDate: "2024-08",
    ...overrides,
  };
}

export function makeImageFamily(overrides: Partial<ImageModelFamily> = {}, variants?: ImageModelVariant[]): ImageModelFamily {
  return {
    id: "flux-fast",
    name: "FLUX Fast",
    provider: "Black Forest Labs",
    headline: "Fast FLUX",
    summary: "Distilled FLUX models",
    updatedLabel: "Updated",
    badges: [],
    defaultVariantId: "black-forest-labs/FLUX.1-schnell",
    variants: variants ?? [makeImageVariant()],
    ...overrides,
  };
}
