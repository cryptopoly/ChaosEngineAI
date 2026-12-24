/**
 * Turn a FastAPI validation error (a list of {loc, msg, type, ctx, input}) into one plain sentence per
 * field, e.g. "Steps must be at most 100 (you entered 248)". Anything that is not that shape returns null.
 */

import i18next from "i18next";

const FIELD_NAMES: Record<string, () => string> = {
  steps: () => i18next.t("errors:validation.field.steps", { defaultValue: "Steps" }),
  guidance: () => i18next.t("errors:validation.field.guidance", { defaultValue: "Guidance" }),
  width: () => i18next.t("errors:validation.field.width", { defaultValue: "Width" }),
  height: () => i18next.t("errors:validation.field.height", { defaultValue: "Height" }),
  numFrames: () => i18next.t("errors:validation.field.numFrames", { defaultValue: "Frames" }),
  fps: () => i18next.t("errors:validation.field.fps", { defaultValue: "Frames per second" }),
  seed: () => i18next.t("errors:validation.field.seed", { defaultValue: "Seed" }),
  batchSize: () => i18next.t("errors:validation.field.batchSize", { defaultValue: "Images" }),
  prompt: () => i18next.t("errors:validation.field.prompt", { defaultValue: "Prompt" }),
  negativePrompt: () => i18next.t("errors:validation.field.negativePrompt", { defaultValue: "Negative prompt" }),
  imageStrength: () => i18next.t("errors:validation.field.imageStrength", { defaultValue: "Image strength" }),
  referenceImagePaths: () => i18next.t("errors:validation.field.referenceImagePaths", { defaultValue: "Reference images" }),
  startImagePath: () => i18next.t("errors:validation.field.startImagePath", { defaultValue: "Start image" }),
  endImagePath: () => i18next.t("errors:validation.field.endImagePath", { defaultValue: "End image" }),
};

function fieldName(loc: unknown): string {
  const parts = Array.isArray(loc) ? loc.filter((part) => typeof part === "string") as string[] : [];
  const last = parts[parts.length - 1] ?? "value";
  if (FIELD_NAMES[last]) return FIELD_NAMES[last]();
  const spaced = last.replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase();
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

function describe(item: Record<string, unknown>): string {
  const field = fieldName(item.loc);
  const ctx = (item.ctx ?? {}) as Record<string, unknown>;
  const entered = item.input !== undefined && typeof item.input !== "object"
    ? i18next.t("errors:validation.entered", { defaultValue: " (you entered {value})", value: String(item.input) })
    : "";
  switch (item.type) {
    case "less_than_equal":
      return i18next.t("errors:validation.atMost", { defaultValue: "{field} must be at most {limit}{entered}.", field, limit: String(ctx.le), entered });
    case "less_than":
      return i18next.t("errors:validation.lessThan", { defaultValue: "{field} must be less than {limit}{entered}.", field, limit: String(ctx.lt), entered });
    case "greater_than_equal":
      return i18next.t("errors:validation.atLeast", { defaultValue: "{field} must be at least {limit}{entered}.", field, limit: String(ctx.ge), entered });
    case "greater_than":
      return i18next.t("errors:validation.moreThan", { defaultValue: "{field} must be more than {limit}{entered}.", field, limit: String(ctx.gt), entered });
    case "string_too_long":
      return i18next.t("errors:validation.textTooLong", { defaultValue: "{field} is too long (at most {limit} characters).", field, limit: String(ctx.max_length) });
    case "string_too_short":
      return i18next.t("errors:validation.textTooShort", { defaultValue: "{field} is too short.", field });
    case "missing":
      return i18next.t("errors:validation.required", { defaultValue: "{field} is required.", field });
    case "too_long":
      return i18next.t("errors:validation.tooMany", { defaultValue: "{field} has too many items (at most {limit}).", field, limit: String(ctx.max_length) });
    default: {
      const msg = typeof item.msg === "string" ? item.msg : i18next.t("errors:validation.notValid", { defaultValue: "is not valid" });
      return `${field}: ${msg}.`;
    }
  }
}

export function friendlyValidationDetail(detail: unknown): string | null {
  if (!Array.isArray(detail) || detail.length === 0) return null;
  const items = detail.filter((item): item is Record<string, unknown> => !!item && typeof item === "object" && "loc" in item);
  if (items.length === 0) return null;
  return items.slice(0, 3).map(describe).join(" ");
}
