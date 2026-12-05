import { useState, type SetStateAction } from "react";
import { useTranslation } from "react-i18next";
import { updateSettings } from "../../api";
import { Panel } from "../../components/Panel";
import type { SettingsDraft } from "../../types/chat";

export interface ProvidersSectionProps {
  settingsDraft: SettingsDraft;
  onSettingsDraftChange: (action: SetStateAction<SettingsDraft>) => void;
  onSaveSettings: () => void;
}

/** Settings > Providers: remote providers and the Hugging Face token (moved out of SettingsTab). */
export function ProvidersSection({ settingsDraft, onSettingsDraftChange, onSaveSettings }: ProvidersSectionProps) {
  const { t } = useTranslation("common");
  // Saving with an empty token field keeps the stored token, so removing it is its own action.
  const [removingHfToken, setRemovingHfToken] = useState(false);
  const [hfTokenError, setHfTokenError] = useState<string | null>(null);
  const removeHfToken = async () => {
    setRemovingHfToken(true);
    setHfTokenError(null);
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
        title={t("settingsTab.providers.title", { defaultValue: "Remote Providers" })}
        subtitle={t("settingsTab.providers.subtitle", {
          defaultValue:
            "Use a cloud API that speaks the OpenAI format when no local model is loaded. Keys are stored on this computer, in your user profile (secrets.json), not in the data folder.",
        })}
        actions={
          <button className="secondary-button" type="button" onClick={() => {
            const id = `remote-${Date.now()}`;
            onSettingsDraftChange((c) => ({
              ...c,
              remoteProviders: [...(c.remoteProviders ?? []), { id, label: "New Provider", apiBase: "https://api.openai.com/v1", apiKey: "", model: "gpt-4o-mini" }],
            }));
          }}>
            {t("settingsTab.providers.addButton", { defaultValue: "+ Add Provider" })}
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
                    onChange={(event) => {
                      const next = [...(settingsDraft.remoteProviders ?? [])];
                      next[idx] = { ...next[idx], label: event.target.value };
                      onSettingsDraftChange((c) => ({ ...c, remoteProviders: next }));
                    }}
                  />
                </label>
                <label>
                  {t("settingsTab.providers.modelField", { defaultValue: "Model name" })}
                  <input
                    className="text-input"
                    type="text"
                    value={provider.model}
                    onChange={(event) => {
                      const next = [...(settingsDraft.remoteProviders ?? [])];
                      next[idx] = { ...next[idx], model: event.target.value };
                      onSettingsDraftChange((c) => ({ ...c, remoteProviders: next }));
                    }}
                  />
                </label>
                <label>
                  {t("settingsTab.providers.apiBaseField", { defaultValue: "API base URL (must be HTTPS)" })}
                  <input
                    className="text-input"
                    type="url"
                    placeholder="https://api.openai.com/v1"
                    value={provider.apiBase}
                    onChange={(event) => {
                      const next = [...(settingsDraft.remoteProviders ?? [])];
                      next[idx] = { ...next[idx], apiBase: event.target.value };
                      onSettingsDraftChange((c) => ({ ...c, remoteProviders: next }));
                    }}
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
                    onChange={(event) => {
                      const next = [...(settingsDraft.remoteProviders ?? [])];
                      next[idx] = { ...next[idx], apiKey: event.target.value };
                      onSettingsDraftChange((c) => ({ ...c, remoteProviders: next }));
                    }}
                  />
                </label>
              </div>
              <div className="button-row">
                <button className="secondary-button" type="button" onClick={() => {
                  const next = (settingsDraft.remoteProviders ?? []).filter((_, i) => i !== idx);
                  onSettingsDraftChange((c) => ({ ...c, remoteProviders: next }));
                }}>
                  {t("settingsTab.providers.removeButton", { defaultValue: "Remove" })}
                </button>
              </div>
            </div>
          ))}
          {(settingsDraft.remoteProviders ?? []).length > 0 ? (
            <div className="button-row">
              <button className="primary-button" type="button" onClick={() => void onSaveSettings()}>
                {t("settingsTab.providers.saveButton", { defaultValue: "Save settings" })}
              </button>
            </div>
          ) : null}
        </div>
      </Panel>

      <Panel
        title={t("settingsTab.huggingFace.title", { defaultValue: "Hugging Face" })}
        subtitle={t("settingsTab.huggingFace.subtitle", {
          defaultValue:
            "Required for gated models like Mistral, Llama, Gemma. Get one at huggingface.co/settings/tokens",
        })}
        actions={
          <button className="primary-button" type="button" onClick={() => void onSaveSettings()}>
            {t("settingsTab.huggingFace.saveButton", { defaultValue: "Save settings" })}
          </button>
        }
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
              onChange={(event) =>
                onSettingsDraftChange((c) => ({ ...c, huggingFaceToken: event.target.value }))
              }
            />
          </label>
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
