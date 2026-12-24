import { useRef, useState, type KeyboardEvent, type SetStateAction } from "react";
import { useTranslation } from "react-i18next";
import { updateSettings } from "../../api";
import { Panel } from "../../components/Panel";
import type { RemoteProvider } from "../../types";
import type { SettingsDraft } from "../../types/chat";
import { fieldInvalid, SaveNote, useSaveNotes } from "./saveNote";
import { providersPayload, type SaveSettingsPatch } from "./settingsPatch";

export interface ProvidersSectionProps {
  settingsDraft: SettingsDraft;
  onSettingsDraftChange: (action: SetStateAction<SettingsDraft>) => void;
  onSaveSettingsPatch: SaveSettingsPatch;
}

type ProviderField = "label" | "model" | "apiBase" | "apiKey";

/**
 * Settings > Providers: remote providers and the Hugging Face token (moved out of SettingsTab).
 * Text saves on leaving a field or on Enter, a row's Add and Remove at once, each with a "Saved" note on its card
 * (SHELL-5). A refused save keeps its reason on the card and marks the field until a save goes through.
 */
export function ProvidersSection({ settingsDraft, onSettingsDraftChange, onSaveSettingsPatch }: ProvidersSectionProps) {
  const { t } = useTranslation("common");
  const { notes, run, clear } = useSaveNotes();
  // The fields typed in since their last save: leaving an untouched field saves nothing.
  const dirty = useRef(new Set<string>());
  // The newest draft, for a save that starts in the same event as the change it saves.
  const draftRef = useRef(settingsDraft);
  draftRef.current = settingsDraft;

  const saveProviders = (key: string, providers: RemoteProvider[], field?: ProviderField) =>
    void run(key, () => onSaveSettingsPatch({ remoteProviders: providersPayload({ ...draftRef.current, remoteProviders: providers }) }), field);

  const editProvider = (idx: number, field: ProviderField, value: string) => {
    dirty.current.add(`${idx}:${field}`);
    const next = [...(settingsDraft.remoteProviders ?? [])];
    next[idx] = { ...next[idx], [field]: value };
    onSettingsDraftChange((c) => ({ ...c, remoteProviders: next }));
  };

  const commitProvider = (idx: number, field: ProviderField) => {
    if (!dirty.current.delete(`${idx}:${field}`)) return;
    const provider = draftRef.current.remoteProviders?.[idx];
    if (provider) saveProviders(provider.id, draftRef.current.remoteProviders ?? [], field);
  };

  const providerKeys = (idx: number, field: ProviderField) => ({
    onBlur: () => commitProvider(idx, field),
    onKeyDown: (event: KeyboardEvent<HTMLInputElement>) => {
      if (event.key === "Enter") commitProvider(idx, field);
    },
  });

  const commitHfToken = () => {
    if (!dirty.current.delete("hf")) return;
    const token = draftRef.current.huggingFaceToken.trim();
    // An empty field keeps the stored token: removing it is "Remove token".
    if (token) void run("hf", () => onSaveSettingsPatch({ huggingFaceToken: token }), "token");
  };

  // Saving with an empty token field keeps the stored token, so removing it is its own action.
  const [removingHfToken, setRemovingHfToken] = useState(false);
  const [hfTokenError, setHfTokenError] = useState<string | null>(null);
  const removeHfToken = async () => {
    setRemovingHfToken(true);
    setHfTokenError(null);
    clear("hf");
    try {
      await updateSettings({ huggingFaceToken: "" });
      onSettingsDraftChange((current) => ({
        ...current,
        huggingFaceToken: "",
        hasHuggingFaceToken: false,
        huggingFaceTokenMasked: "",
      }));
    } catch (err) {
      setHfTokenError(err instanceof Error ? err.message : String(err));
    } finally {
      setRemovingHfToken(false);
    }
  };

  return (
    <div className="content-grid settings-section-grid">
      <Panel
        title={t("settingsTab.providers.title", { defaultValue: "Remote providers" })}
        subtitle={t("settingsTab.providers.subtitle", {
          defaultValue:
            "Use a cloud API that speaks the OpenAI format when no local model is loaded. Keys are stored on this computer, in your user profile (secrets.json), not in the data folder.",
        })}
        actions={
          <button className="secondary-button" type="button" onClick={() => {
            const id = `remote-${Date.now()}`;
            const next = [
              ...(settingsDraft.remoteProviders ?? []),
              { id, label: t("settingsTab.providers.newName", { defaultValue: "New provider" }), apiBase: "https://api.openai.com/v1", apiKey: "", model: "gpt-4o-mini" },
            ];
            onSettingsDraftChange((c) => ({ ...c, remoteProviders: next }));
            saveProviders(id, next);
          }}>
            {t("settingsTab.providers.addButton", { defaultValue: "+ Add provider" })}
          </button>
        }
      >
        <div className="control-stack">
          {(settingsDraft.remoteProviders ?? []).length === 0 ? (
            <p className="empty-state">
              {t("settingsTab.providers.emptyState", {
                defaultValue: "No remote providers configured. Add one to use cloud models as a fallback.",
              })}
            </p>
          ) : null}
          {(settingsDraft.remoteProviders ?? []).map((provider, idx) => (
            <div key={provider.id} className="remote-provider-card">
              <div className="field-grid">
                <label>
                  {t("settingsTab.providers.labelField", { defaultValue: "Label" })}
                  <input
                    className="text-input"
                    type="text"
                    value={provider.label}
                    aria-invalid={fieldInvalid(notes[provider.id], "label") || undefined}
                    onChange={(event) => editProvider(idx, "label", event.target.value)}
                    {...providerKeys(idx, "label")}
                  />
                </label>
                <label>
                  {t("settingsTab.providers.modelField", { defaultValue: "Model name" })}
                  <input
                    className="text-input"
                    type="text"
                    value={provider.model}
                    aria-invalid={fieldInvalid(notes[provider.id], "model") || undefined}
                    onChange={(event) => editProvider(idx, "model", event.target.value)}
                    {...providerKeys(idx, "model")}
                  />
                </label>
                <label>
                  {t("settingsTab.providers.apiBaseField", { defaultValue: "API base URL (must be HTTPS)" })}
                  <input
                    className="text-input"
                    type="url"
                    placeholder="https://api.openai.com/v1"
                    value={provider.apiBase}
                    aria-invalid={fieldInvalid(notes[provider.id], "apiBase") || undefined}
                    onChange={(event) => editProvider(idx, "apiBase", event.target.value)}
                    {...providerKeys(idx, "apiBase")}
                  />
                </label>
                <label>
                  {t("settingsTab.providers.apiKeyField", { defaultValue: "API key" })}
                  <input
                    className="text-input"
                    type="password"
                    placeholder={
                      provider.hasApiKey
                        ? provider.apiKeyMasked ||
                          t("settingsTab.providers.apiKeyStoredPlaceholder", {
                            defaultValue: "•••• stored ••••",
                          })
                        : t("settingsTab.providers.apiKeyPlaceholder", { defaultValue: "sk-..." })
                    }
                    value={provider.apiKey ?? ""}
                    aria-invalid={fieldInvalid(notes[provider.id], "apiKey") || undefined}
                    onChange={(event) => editProvider(idx, "apiKey", event.target.value)}
                    {...providerKeys(idx, "apiKey")}
                  />
                </label>
              </div>
              <SaveNote state={notes[provider.id]} testId="provider-note" />
              <div className="button-row">
                <button className="secondary-button" type="button" onClick={() => {
                  const next = (settingsDraft.remoteProviders ?? []).filter((_, i) => i !== idx);
                  dirty.current.clear();
                  clear(provider.id);
                  onSettingsDraftChange((c) => ({ ...c, remoteProviders: next }));
                  saveProviders("providers", next);
                }}>
                  {t("settingsTab.providers.removeButton", { defaultValue: "Remove" })}
                </button>
              </div>
            </div>
          ))}
          <SaveNote state={notes.providers} testId="providers-note" />
        </div>
      </Panel>

      <Panel
        title={t("settingsTab.huggingFace.title", { defaultValue: "Hugging Face" })}
        subtitle={t("settingsTab.huggingFace.subtitle", {
          defaultValue:
            "Required for gated models like Mistral, Llama, Gemma. Get one at huggingface.co/settings/tokens",
        })}
      >
        <div className="control-stack">
          <label>
            {t("settingsTab.huggingFace.tokenLabel", { defaultValue: "Hugging Face token" })}
            <input
              className="text-input"
              type="password"
              placeholder={
                settingsDraft.hasHuggingFaceToken
                  ? settingsDraft.huggingFaceTokenMasked ||
                    t("settingsTab.huggingFace.tokenStoredPlaceholder", { defaultValue: "•••• stored ••••" })
                  : t("settingsTab.huggingFace.tokenPlaceholder", { defaultValue: "hf_..." })
              }
              value={settingsDraft.huggingFaceToken}
              aria-invalid={fieldInvalid(notes.hf, "token") || undefined}
              onChange={(event) => {
                dirty.current.add("hf");
                onSettingsDraftChange((c) => ({ ...c, huggingFaceToken: event.target.value }));
              }}
              onBlur={commitHfToken}
              onKeyDown={(event) => {
                if (event.key === "Enter") commitHfToken();
              }}
            />
          </label>
          <SaveNote state={notes.hf} testId="hf-token-note" />
          {settingsDraft.hasHuggingFaceToken ? (
            <div className="button-row">
              <button
                className="secondary-button"
                type="button"
                disabled={removingHfToken}
                onClick={() => void removeHfToken()}
              >
                {t("settingsTab.huggingFace.removeButton", { defaultValue: "Remove token" })}
              </button>
            </div>
          ) : null}
          {hfTokenError ? <p className="error-text">{hfTokenError}</p> : null}
          <p className="muted-text">
            {t("settingsTab.huggingFace.helpText", {
              defaultValue:
                "Stored on this computer. Used whenever a download needs your Hugging Face account, for example a gated model.",
            })}
          </p>
        </div>
      </Panel>
    </div>
  );
}
