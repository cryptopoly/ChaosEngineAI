import { beforeEach, describe, expect, it, vi } from "vitest";

const api = vi.hoisted(() => ({ getImageMissingPictures: vi.fn(), deleteImageOutput: vi.fn() }));
vi.mock("../../../api", () => api);
const ask = vi.hoisted(() => ({ appConfirmAction: vi.fn() }));
vi.mock("../../../utils/appConfirm", () => ask);

import type { InputImage } from "../../../components/InputImagePicker";
import type { ImageModelVariant, ImageOutputArtifact } from "../../../types";
import { imageVariantUsable } from "../../../utils/images";
import { loadFailed, loadStarted } from "../../../utils/outputsLoad";
import { deleteArtifact, hydrateFormFromArtifact, varyImageSeed, withNewOutputs } from "../galleryActions";
import hookSource from "../../../hooks/useImageState.ts?raw";

function picture(artifactId: string, over: Partial<ImageOutputArtifact> = {}): ImageOutputArtifact {
  return {
    artifactId, modelId: "m", modelName: "M", prompt: "a pier", width: 1024, height: 1024, steps: 8, guidance: 1, seed: 7,
    createdAt: "2026-12-01T10:00:00Z", durationSeconds: 3, previewUrl: `/api/images/outputs/${artifactId}/preview`,
    imagePath: `/out/${artifactId}.png`, ...over,
  };
}

/** A form that already holds a picture and a strength of its own, as after another run. */
function form(imageOutputs: ImageOutputArtifact[] = []) {
  const state = {
    references: [{ path: "/stale.png", name: "stale.png" }] as InputImage[], strength: 0.9, error: null as string | null,
    prompt: "typed", model: "picked", studioOpened: 0,
  };
  const noop = () => undefined;
  const deps = {
    makerUnusable: null as string | null,
    setSelectedImageModelId: (id: string) => { state.model = id; }, setImagePrompt: (text: string) => { state.prompt = text; }, setImageNegativePrompt: noop, setImageWidth: noop, setImageHeight: noop,
    setImageSteps: noop, setImageGuidance: noop, setImageBatchSize: noop, setImageQualityPreset: noop,
    setImageUseRandomSeed: noop, setImageSeedInput: noop,
    openImageStudio: () => { state.error = null; state.studioOpened += 1; },
    imageOutputs,
    setImageReferences: (images: InputImage[]) => { state.references = images; },
    setImageReferenceStrength: (strength: number) => { state.strength = strength; },
    setError: (message: string | null) => { state.error = message; },
  };
  return { state, deps };
}

beforeEach(() => {
  api.getImageMissingPictures.mockReset().mockResolvedValue([]);
  api.deleteImageOutput.mockReset().mockResolvedValue({ deleted: "x" });
  ask.appConfirmAction.mockReset().mockResolvedValue(true);
});

describe("Use same settings brings back the pictures a result was made from (M6)", () => {
  it("puts them in the form in order, with their strength and the gallery's own small copy", async () => {
    const { state, deps } = form([picture("fox")]);
    await hydrateFormFromArtifact(picture("a", { referenceImagePaths: ["/out/fox.png", "C:\\pics\\sea.jpg"], imageStrength: 0.25 }), false, deps);
    expect(state.references).toEqual([
      { path: "/out/fox.png", name: "fox.png", previewUrl: "/api/images/outputs/fox/preview" },
      { path: "C:\\pics\\sea.jpg", name: "sea.jpg", previewUrl: undefined },
    ]);
    expect(state.strength).toBe(0.25);
    expect(state.error).toBeNull();
  });

  it("clears a picture left in the form when the result was made without one, and asks the backend nothing", async () => {
    const { state, deps } = form();
    await hydrateFormFromArtifact(picture("a"), false, deps);
    expect(state.references).toEqual([]);
    expect(api.getImageMissingPictures).not.toHaveBeenCalled();
  });

  it("leaves out a picture that is gone and names it", async () => {
    api.getImageMissingPictures.mockResolvedValue(["/out/fox.png"]);
    const { state, deps } = form();
    await hydrateFormFromArtifact(picture("a", { referenceImagePaths: ["/out/fox.png", "/out/sea.png"] }), false, deps);
    expect(state.references.map((image) => image.path)).toEqual(["/out/sea.png"]);
    expect(state.error).toContain("fox.png");
    expect(state.error).not.toContain("/out/");
  });

  it("leaves the form to the picture asked for last when an earlier answer comes late", async () => {
    let answer: (paths: string[]) => void = () => undefined;
    api.getImageMissingPictures.mockReturnValue(new Promise((resolve) => { answer = resolve; }));
    const { state, deps } = form();
    const first = hydrateFormFromArtifact(picture("a", { referenceImagePaths: ["/out/fox.png"] }), false, deps);
    await hydrateFormFromArtifact(picture("b"), false, deps);
    answer([]);
    await first;
    expect(state.references).toEqual([]);
  });

  it("keeps the pictures when the backend cannot say", async () => {
    api.getImageMissingPictures.mockRejectedValue(new Error("offline"));
    const { state, deps } = form();
    await hydrateFormFromArtifact(picture("a", { referenceImagePaths: ["/out/fox.png"] }), false, deps);
    expect(state.references.map((image) => image.path)).toEqual(["/out/fox.png"]);
  });
});

describe("a picture whose model is no longer here", () => {
  it("says so and leaves the form, the model and the page alone", async () => {
    const { state, deps } = form();
    const given = await hydrateFormFromArtifact(picture("a", { modelName: "Old model" }), false, { ...deps, makerUnusable: "Old model is not here." });
    expect(given).toBeNull();
    expect(state).toMatchObject({ prompt: "typed", model: "picked", studioOpened: 0, references: [{ path: "/stale.png", name: "stale.png" }] });
    expect(state.error).toBe("Old model is not here.");
  });

  it("starts no Vary seed run with another model", async () => {
    const { submit, closeDialog, state } = await vary(picture("a", { modelName: "Old model" }), "Old model is not here.");
    expect(submit).not.toHaveBeenCalled();
    expect(closeDialog).toHaveBeenCalledWith(false);
    expect(state.error).toBe("Old model is not here.");
  });
});

describe("which models can be used now", () => {
  const variant = (over: Partial<ImageModelVariant>) => ({ id: "x", availableLocally: true, ...over }) as ImageModelVariant;
  it("an installed one whose engine is here", () => {
    expect(imageVariantUsable(variant({}), false)).toBe(true);
    expect(imageVariantUsable(variant({ availableLocally: false }), true)).toBe(false);
    expect(imageVariantUsable(variant({ nunchakuRepo: "pack" }), false)).toBe(false);
    expect(imageVariantUsable(variant({ nunchakuRepo: "pack" }), null)).toBe(true);
    expect(imageVariantUsable(variant({ engineMissing: { engine: "sdcpp", name: "stable-diffusion.cpp", installable: false, downloadGb: null, message: "" } }), true)).toBe(false);
    expect(imageVariantUsable(null, true)).toBe(false);
  });
});

const vary = async (artifact: ImageOutputArtifact, makerUnusable: string | null = null) => {
  const { state, deps } = form();
  const submit = vi.fn().mockResolvedValue(undefined);
  const closeDialog = vi.fn();
  await varyImageSeed(artifact, {
    imageQualityPreset: "balanced",
    hydrateFormFromArtifact: (item, randomize) => hydrateFormFromArtifact(item, randomize, { ...deps, makerUnusable }),
    setShowImageGenerationModal: closeDialog,
    submitImageGeneration: submit,
  });
  return { state, submit, closeDialog };
};

describe("Vary seed (M6)", () => {
  it("sends the saved pictures with the run, not the form's", async () => {
    const { submit } = await vary(picture("a", { referenceImagePaths: ["/out/fox.png"], imageStrength: 0.3 }));
    expect(submit).toHaveBeenCalledTimes(1);
    expect(submit.mock.calls[0][0]).toMatchObject({ referenceImages: [{ path: "/out/fox.png" }], imageStrength: 0.3 });
  });

  it("sends no picture on purpose when the result was made without one", async () => {
    const { submit } = await vary(picture("a"));
    expect(submit.mock.calls[0][0].referenceImages).toEqual([]);
    // The hook reads the form only when the run brings no list of its own: an empty list wins.
    expect(hookSource).toContain("(overrides?.referenceImages ?? imageReferences).slice(0, referenceLimit)");
    expect(hookSource).toContain("overrides?.imageStrength ?? imageReferenceStrength");
  });

  it("starts nothing when a picture is gone, and says which", async () => {
    api.getImageMissingPictures.mockResolvedValue(["/out/fox.png"]);
    const { state, submit, closeDialog } = await vary(picture("a", { referenceImagePaths: ["/out/fox.png"] }));
    expect(submit).not.toHaveBeenCalled();
    expect(closeDialog).toHaveBeenCalledWith(false);
    expect(state.error).toMatch(/^No new picture was made.*fox\.png/);
  });
});

describe("the gallery's list without the whole list in every answer (M2)", () => {
  it("puts just-made pictures first, once each", () => {
    const list = [picture("b"), picture("a")];
    expect(withNewOutputs([picture("c"), picture("b")], list).map((item) => item.artifactId)).toEqual(["c", "b", "a"]);
  });

  const listAfterDelete = async (list: ImageOutputArtifact[], id: string) => {
    await deleteArtifact(id, {
      imageGenerationArtifacts: [], showImageGenerationModal: false, imageBusy: false,
      setImageOutputs: (next) => { list = typeof next === "function" ? next(list) : next; },
      setImageGenerationArtifacts: () => undefined, setSelectedImageGenerationArtifactId: () => undefined,
      setShowImageGenerationModal: () => undefined, setError: () => undefined,
    });
    return list;
  };

  it("asks first, and leaves the picture alone when the answer is no (IMG-05)", async () => {
    ask.appConfirmAction.mockResolvedValue(false);
    expect((await listAfterDelete([picture("b"), picture("a")], "b")).map((item) => item.artifactId)).toEqual(["b", "a"]);
    expect(api.deleteImageOutput).not.toHaveBeenCalled();
    expect(ask.appConfirmAction).toHaveBeenCalledWith("Delete this image and its file? This cannot be undone.", "delete");
  });

  it("keeps the pictures of a run that ended while the question was open", async () => {
    let dialog = [picture("a")];
    let shown: string | null = "a";
    await deleteArtifact("z", {
      imageGenerationArtifacts: [], showImageGenerationModal: false, imageBusy: true,
      setImageOutputs: () => undefined, setShowImageGenerationModal: () => undefined, setError: () => undefined,
      setImageGenerationArtifacts: (next) => { dialog = typeof next === "function" ? next(dialog) : next; },
      setSelectedImageGenerationArtifactId: (next) => { shown = typeof next === "function" ? next(shown) : next; },
    });
    expect(dialog.map((item) => item.artifactId)).toEqual(["a"]);
    expect(shown).toBe("a");
  });

  it("takes a deleted picture out", async () => {
    expect((await listAfterDelete([picture("b"), picture("a")], "b")).map((item) => item.artifactId)).toEqual(["a"]);
  });

  it("takes one out, as the backend does, when a copied folder shows the same picture twice", async () => {
    const list = await listAfterDelete([picture("a", { metadataPath: "/out/1/a.json" }), picture("a", { metadataPath: "/out/2/a.json" })], "a");
    expect(list.map((item) => item.metadataPath)).toEqual(["/out/2/a.json"]);
  });
});

describe("how a gallery's list stands (M8)", () => {
  it("fails only when nothing was read yet, and Try again shows loading", () => {
    expect(loadFailed("loading")).toBe("failed");
    expect(loadFailed("ready")).toBe("ready");
    expect(loadStarted("failed")).toBe("loading");
    expect(loadStarted("ready")).toBe("ready");
  });
});
