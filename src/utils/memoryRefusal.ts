/**
 * A picture, clip, song or sound that the backend refused for lack of memory, in the app's language. The refusal says its
 * sentence as a key and figures beside the English one (`memory_gate.say`); every screen reads it through `readErrorDetail`.
 */
import i18next from "i18next";

interface Said {
  key: string;
  name?: string | null;
  [figure: string]: unknown;
}

/** Null when the error is no such refusal, or one of a newer backend: its own sentence is shown then. */
export function memoryRefusalText(say: unknown): string | null {
  if (!say || typeof say !== "object") return null;
  const figures = say as Said;
  const name = figures.name || i18next.t("studio:memoryRefusal.model", { defaultValue: "This model" });
  const values = { ...figures, name } as Record<string, string | number>;
  switch (figures.key) {
    case "modelTotal":
      return i18next.t("studio:memoryRefusal.modelTotal", { ...values, defaultValue: "{name} needs about {need} GB of free memory, and this computer has {total} GB in all, so it cannot run here. Choose a smaller model." });
    case "modelFree":
      return i18next.t("studio:memoryRefusal.modelFree", { ...values, defaultValue: "{name} needs about {need} GB of free memory, but only {free} GB is free. Close other apps, unload the other models, or choose a smaller one." });
    case "sizeTotal":
      return i18next.t("studio:memoryRefusal.sizeTotal", { ...values, defaultValue: "{width}x{height} with {name} needs about {need} GB of free memory, and this computer has {total} GB in all. Try {fitWidth}x{fitHeight} or smaller." });
    case "sizeFree":
      return i18next.t("studio:memoryRefusal.sizeFree", { ...values, defaultValue: "{width}x{height} with {name} needs about {need} GB of free memory, but only {free} GB is free. Try {fitWidth}x{fitHeight} or smaller, or close other apps and unload models." });
    case "sizeCard":
      return i18next.t("studio:memoryRefusal.sizeCard", { ...values, defaultValue: "{width}x{height} with {name} needs about {need} GB of free memory on the graphics card, but only {free} GB is free. Try {fitWidth}x{fitHeight} or smaller, or close other apps and unload models." });
    case "low":
      return i18next.t("studio:memoryRefusal.low", { ...values, defaultValue: "Only {free} GB of memory is free, and at least {need} GB is needed. Unload models or close other apps, then try again." });
    case "pressure":
      return i18next.t("studio:memoryRefusal.pressure", { ...values, defaultValue: "The memory of this computer is {percent}% in use, so the run was not started. Unload models or close other apps, then try again." });
    default:
      return null;
  }
}
