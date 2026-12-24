/**
 * Settings save one change at a time (SHELL-5, D0291). After a save, only the fields that were sent are taken
 * from the backend's answer, so a field being typed in meanwhile keeps what the user typed.
 */

import type { SettingsDraft } from "../../types/chat";
import type { SettingsUpdateResponse, UpdateSettingsPayload } from "../../types";

/** Save some settings now; resolves with the backend's answer, throws its refusal. */
export type SaveSettingsPatch = (patch: UpdateSettingsPayload, options?: { revert?: boolean }) => Promise<SettingsUpdateResponse>;

type ProviderPatch = NonNullable<UpdateSettingsPayload["remoteProviders"]>[number];

/** The remote providers as the backend wants them: the draft's rows with their typed key (empty keeps a stored one). */
export function providersPayload(draft: SettingsDraft): ProviderPatch[] {
  return (draft.remoteProviders ?? []).map((p) => ({
    id: p.id,
    label: p.label,
    apiBase: p.apiBase,
    apiKey: p.apiKey ?? "",
    model: p.model,
  }));
}

/**
 * ``current`` with the saved values of the fields in ``patch`` (``saved`` is the backend's answer as a draft).
 * A provider keeps the label, model and address in the draft (they may have been typed since) and takes the
 * stored-key state from the answer; its typed key is cleared once it was the one saved. The same for the
 * Hugging Face token.
 */
export function mergeSavedSettings(current: SettingsDraft, saved: SettingsDraft, patch: UpdateSettingsPayload): SettingsDraft {
  const next: SettingsDraft = { ...current };
  if (patch.modelDirectories !== undefined || patch.modelDirectoryChange !== undefined) next.modelDirectories = saved.modelDirectories;
  if (patch.dataDirectory !== undefined) next.dataDirectory = saved.dataDirectory;
  if (patch.imageOutputsDirectory !== undefined) next.imageOutputsDirectory = saved.imageOutputsDirectory;
  if (patch.videoOutputsDirectory !== undefined) next.videoOutputsDirectory = saved.videoOutputsDirectory;
  if (patch.locale !== undefined) next.locale = saved.locale;
  if (patch.clockFormat !== undefined) next.clockFormat = saved.clockFormat;
  if (patch.huggingFaceToken !== undefined) {
    next.hasHuggingFaceToken = saved.hasHuggingFaceToken;
    next.huggingFaceTokenMasked = saved.huggingFaceTokenMasked;
    if (current.huggingFaceToken === (patch.huggingFaceToken ?? "")) next.huggingFaceToken = "";
  }
  if (patch.remoteProviders !== undefined) {
    const sent = new Map(patch.remoteProviders.map((p) => [p.id, p]));
    const stored = new Map((saved.remoteProviders ?? []).map((p) => [p.id, p]));
    next.remoteProviders = (current.remoteProviders ?? []).map((provider) => {
      const answer = stored.get(provider.id);
      if (!answer) return provider;
      const keySaved = (sent.get(provider.id)?.apiKey ?? "") === (provider.apiKey ?? "");
      return {
        ...provider,
        hasApiKey: answer.hasApiKey,
        apiKeyMasked: answer.apiKeyMasked,
        apiKey: keySaved ? "" : provider.apiKey,
      };
    });
  }
  return next;
}

/** ``current`` with the fields in ``patch`` put back to their last saved values (a refused list change). */
export function revertSettings(current: SettingsDraft, saved: SettingsDraft, patch: UpdateSettingsPayload): SettingsDraft {
  const next: SettingsDraft = { ...current };
  if (patch.modelDirectoryChange !== undefined) next.modelDirectories = saved.modelDirectories;
  for (const key of Object.keys(patch) as (keyof UpdateSettingsPayload)[]) {
    if (key in saved && key !== "huggingFaceToken" && key !== "remoteProviders") {
      (next as Record<string, unknown>)[key] = (saved as Record<string, unknown>)[key];
    }
  }
  return next;
}
