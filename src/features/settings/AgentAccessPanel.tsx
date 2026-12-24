import { useCallback, useEffect, useState } from "react";
import { maskSecretsIn } from "../../utils/secretMask";
import { useTranslation } from "react-i18next";
import { getAgentAccess, updateAgentAccess } from "../../api";
import type { AgentAccess } from "../../api";
import type { AgentAccessPatch } from "../../api/admin";
import { Panel } from "../../components/Panel";
import { RevealSecretButton } from "../../components/RevealSecretButton";
import { CopyButton } from "../../components/CopyButton";
import { Disclosure } from "../../components/Disclosure";
import { SnippetDisclosure } from "./SnippetDisclosure";

interface AgentAccessPanelProps {
  backendOnline: boolean;
}

/** Quote a header value for a POSIX shell; the token is URL-safe so this is belt and braces. */
function shellQuote(value: string): string {
  return `"${value.replace(/(["\\$`])/g, "\\$1")}"`;
}

export function agentConfigLine(access: AgentAccess, token: string = access.token): string {
  return `claude mcp add --transport http chaosengine ${access.mcpUrl} --header ${shellQuote(`Authorization: Bearer ${token}`)}`;
}

export function agentStdioLine(access: AgentAccess): string | null {
  if (!access.stdioCommand) return null;
  return `claude mcp add chaosengine -- ${access.stdioCommand.map(shellQuote).join(" ")}`;
}

export function agentConfigJson(access: AgentAccess): string {
  return JSON.stringify(
    {
      mcpServers: {
        chaosengine: {
          type: "http",
          url: access.mcpUrl,
          headers: { Authorization: `Bearer ${access.token}` },
        },
      },
    },
    null,
    2,
  );
}

/** What agents may do here and from where: while other computers can reach the server they can use it too (AA-21). */
export function AgentAccessHint({ enabled, remote = false }: { enabled: boolean; remote?: boolean }) {
  const { t } = useTranslation("common");
  if (remote) {
    return (
      <p className="muted-text">
        {enabled
          ? t("agentReach.on", {
              defaultValue:
                "Agents run one job at a time and can only use models you have already downloaded. This server is open to other computers, so an agent on one of them can use it too with the token below: give the token only to people you trust.",
            })
          : t("agentReach.off", {
              defaultValue:
                "Off by default. Once it is on, agents run one job at a time and can only use models you have already downloaded. This server is open to other computers, so an agent on one of them can use it too with the token shown here.",
            })}
      </p>
    );
  }
  return (
    <p className="muted-text">
      {enabled
        ? t("settingsTab.agentAccess.hint", {
            defaultValue:
              "Agents run one job at a time, only on this computer, and need the token below. They can only use models you have already downloaded.",
          })
        : t("settingsTab.agentAccess.hintOff", {
            defaultValue:
              "Off by default. Once it is on, agents run one job at a time, only on this computer, and need the token shown here. They can only use models you have already downloaded.",
          })}
    </p>
  );
}

export function AgentAccessPanel({ backendOnline }: AgentAccessPanelProps) {
  const { t } = useTranslation("common");
  const [access, setAccess] = useState<AgentAccess | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Tokens in the snippets are masked on screen until Reveal; Copy copies the real snippet.
  const [revealTokens, setRevealTokens] = useState(false);
  const toggleReveal = () => setRevealTokens((v) => !v);
  const shown = (snippet: string) => (revealTokens || !access ? snippet : maskSecretsIn(snippet, [access.token, access.readToken]));

  useEffect(() => {
    if (!backendOnline) return;
    let cancelled = false;
    getAgentAccess()
      .then((value) => {
        if (!cancelled) setAccess(value);
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, [backendOnline]);

  const apply = useCallback(async (patch: AgentAccessPatch) => {
    setBusy(true);
    setError(null);
    try {
      setAccess(await updateAgentAccess(patch));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }, []);

  return (
    <Panel
      title={t("settingsTab.agentAccess.title", { defaultValue: "Agent access" })}
      subtitle={t("settingsTab.agentAccess.subtitle", {
        defaultValue: "Let an AI agent (a coding assistant or another MCP client) make images, video, speech and transcripts here.",
      })}
      className="settings-integrations-panel"
    >
      <div className="control-stack">
        <label className="check-row">
          <input
            type="checkbox"
            checked={access?.enabled ?? false}
            disabled={busy || !backendOnline || access === null}
            onChange={(event) => void apply({ enabled: event.target.checked })}
          />
          {t("settingsTab.agentAccess.switch", { defaultValue: "Allow agents to use ChaosEngineAI" })}
        </label>
        <AgentAccessHint enabled={access?.enabled ?? false} remote={access?.remoteAccess} />
        {error ? <p className="error-text">{error}</p> : null}
        {/* The setup lines, token and permissions only matter once agents are allowed (SHELL-4). */}
        {access?.enabled ? (
          <>
            <SnippetDisclosure
              id="agent-claude-code"
              title={t("settingsTab.agentAccess.claudeCode", { defaultValue: "Claude Code" })}
              text={agentConfigLine(access)}
              shown={shown(agentConfigLine(access))}
              revealed={revealTokens}
              onToggleReveal={toggleReveal}
            />
            <SnippetDisclosure
              id="agent-json"
              title={t("settingsTab.agentAccess.otherClients", { defaultValue: "Other MCP clients (JSON)" })}
              text={agentConfigJson(access)}
              shown={shown(agentConfigJson(access))}
              revealed={revealTokens}
              onToggleReveal={toggleReveal}
            />
            {agentStdioLine(access) ? (
              <SnippetDisclosure
                id="agent-stdio"
                title={t("settingsTab.agentAccess.stdio", { defaultValue: "Clients that only start local programs (stdio)" })}
                text={agentStdioLine(access) ?? ""}
                shown={shown(agentStdioLine(access) ?? "")}
                revealed={revealTokens}
                onToggleReveal={toggleReveal}
              />
            ) : null}
            <Disclosure id="agent-permissions" title={t("settingsTab.agentAccess.permissions", { defaultValue: "Permissions" })}>
              <p className="muted-text">
                {t("settingsTab.agentAccess.permissionsHint", {
                  defaultValue: "The main token can read, make things and move files. Nothing else unless you tick it.",
                })}
              </p>
              <label className="check-row">
                <input
                  type="checkbox"
                  checked={access.scopes.includes("clone")}
                  disabled={busy}
                  onChange={(event) =>
                    void apply({
                      scopes: event.target.checked ? [...access.scopes, "clone"] : access.scopes.filter((s) => s !== "clone"),
                    })
                  }
                />
                {t("settingsTab.agentAccess.scopeClone", { defaultValue: "Allow voice cloning" })}
              </label>
              {access.scopes.includes("clone") ? (
                <label className="check-row">
                  <input
                    type="checkbox"
                    checked={access.remoteClone}
                    disabled={busy}
                    onChange={(event) => void apply({ remoteClone: event.target.checked })}
                  />
                  {t("settingsTab.agentAccess.remoteClone", { defaultValue: "Also allow cloning from other computers" })}
                </label>
              ) : null}
              <p className="muted-text">
                {t("settingsTab.agentAccess.readTokenHint", {
                  defaultValue: "For a dashboard or watcher: it can look at status and jobs but cannot make or change anything.",
                })}
              </p>
              {access.readToken ? (
                <div className="integration-card integration-card--flat">
                  <div className="integration-card-header">
                    <strong>{t("settingsTab.agentAccess.readTokenLabel", { defaultValue: "Read-only token (Claude Code)" })}</strong>
                    <div className="button-row integration-card-actions">
                      <RevealSecretButton revealed={revealTokens} onToggle={toggleReveal} />
                      <CopyButton text={agentConfigLine(access, access.readToken)} />
                    </div>
                  </div>
                  <pre className="integration-snippet">{shown(agentConfigLine(access, access.readToken))}</pre>
                  <div>
                    <button className="secondary-button" type="button" disabled={busy} onClick={() => void apply({ readToken: false })}>
                      {t("settingsTab.agentAccess.readTokenRemove", { defaultValue: "Remove the read-only token" })}
                    </button>
                  </div>
                </div>
              ) : (
                <div>
                  <button className="secondary-button" type="button" disabled={busy} onClick={() => void apply({ readToken: true })}>
                    {t("settingsTab.agentAccess.readTokenMake", { defaultValue: "Make a read-only token" })}
                  </button>
                </div>
              )}
            </Disclosure>
            <div>
              <button className="secondary-button" type="button" disabled={busy} onClick={() => void apply({ rotateToken: true })}>
                {t("settingsTab.agentAccess.rotate", { defaultValue: "Make a new token" })}
              </button>
              <p className="muted-text">
                {t("settingsTab.agentAccess.rotateHint", {
                  defaultValue: "The old token stops working at once. Agents need the new line.",
                })}
              </p>
            </div>
          </>
        ) : null}
      </div>
    </Panel>
  );
}
