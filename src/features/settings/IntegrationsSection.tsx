import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Panel } from "../../components/Panel";
import { maskSecretsIn } from "../../utils/secretMask";
import { AgentAccessPanel } from "./AgentAccessPanel";
import { SnippetDisclosure } from "./SnippetDisclosure";

export interface IntegrationsSectionProps {
  backendOnline: boolean;
  serverLocalhostUrl: string | undefined;
  serverPort: number;
  loadedModelName: string | undefined;
  apiToken: string | null;
}

/** Settings > Integrations: agent access and the setup snippets for client programs (moved out of SettingsTab). */
export function IntegrationsSection({
  backendOnline,
  serverLocalhostUrl,
  serverPort,
  loadedModelName,
  apiToken,
}: IntegrationsSectionProps) {
  const { t } = useTranslation("common");
  const integrationApiToken = apiToken ?? "<chaosengine-api-token>";
  // The key in the integration snippets is masked on screen until Reveal; Copy copies the real snippet.
  const [revealIntegrationKey, setRevealIntegrationKey] = useState(false);

  return (
    <div className="content-grid settings-section-grid">
      <AgentAccessPanel backendOnline={backendOnline} />
      <Panel
        title={t("settingsTab.integrations.title", { defaultValue: "Integrations" })}
        subtitle={t("settingsTab.integrations.subtitle", {
          defaultValue: "Connect external tools to ChaosEngineAI's OpenAI-compatible API.",
        })}
        className="settings-integrations-panel"
      >
        <div className="control-stack">
          <p className="muted-text">
            {t("settingsTab.integrations.intro", {
              defaultValue: "Use these snippets to connect popular tools to ChaosEngineAI as their LLM backend. The server must be running on",
            })}{" "}
            <span className="mono-text">{serverLocalhostUrl ?? `http://127.0.0.1:${serverPort}/v1`}</span>.
          </p>
          {[
            { name: "Continue.dev (VS Code)", config: `{\n  "models": [{\n    "title": "ChaosEngineAI",\n    "provider": "openai",\n    "model": "${loadedModelName ?? "current-model"}",\n    "apiBase": "${serverLocalhostUrl ?? `http://127.0.0.1:${serverPort}/v1`}",\n    "apiKey": "${integrationApiToken}"\n  }]\n}` },
            { name: "Goose", config: `# In ~/.config/goose/config.yaml\nGOOSE_PROVIDER: openai\nGOOSE_MODEL: ${loadedModelName ?? "current-model"}\nOPENAI_BASE_URL: ${serverLocalhostUrl ?? `http://127.0.0.1:${serverPort}/v1`}\nOPENAI_API_KEY: ${integrationApiToken}` },
            { name: "Cursor", config: `1. Settings → Models → Add Model\n2. OpenAI API Key: ${integrationApiToken}\n3. Override OpenAI Base URL: ${serverLocalhostUrl ?? `http://127.0.0.1:${serverPort}/v1`}\n4. Add custom model: ${loadedModelName ?? "current-model"}` },
          ].map((item) => (
            <SnippetDisclosure
              key={item.name}
              id={`integration-${item.name.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`}
              title={item.name}
              text={item.config}
              shown={revealIntegrationKey ? item.config : maskSecretsIn(item.config, [apiToken])}
              revealed={revealIntegrationKey}
              onToggleReveal={apiToken ? () => setRevealIntegrationKey((v) => !v) : undefined}
            />
          ))}
        </div>
      </Panel>
    </div>
  );
}
