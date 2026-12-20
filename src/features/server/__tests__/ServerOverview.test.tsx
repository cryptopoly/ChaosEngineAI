import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { ServerOverview, type ServerOverviewProps } from "../ServerOverview";

function props(over: Partial<ServerOverviewProps> & { lan?: boolean; requireKey?: boolean } = {}): ServerOverviewProps {
  const { lan = false, requireKey = true, ...rest } = over;
  return {
    serverStatus: "running",
    serverPort: 8961,
    localServerUrl: "http://127.0.0.1:8961/v1",
    primaryLanUrl: lan ? "http://192.168.1.5:8961/v1" : null,
    primaryLanOrigin: lan ? "192.168.1.5" : null,
    remoteAccessActive: lan,
    remoteAccessRequested: lan,
    preferredPortUnavailable: false,
    busyAction: null,
    busy: false,
    backendOnline: true,
    warmModels: [],
    serverLoading: null,
    requestsServed: 0,
    activeConnections: 0,
    engineLabel: "",
    activeGenerations: [],
    settingsDraft: { preferredServerPort: 8961, allowRemoteConnections: lan, requireApiAuth: requireKey },
    apiToken: "abc123",
    recentOrphanedWorkers: [],
    selectedServerOptionKey: null,
    onOpenModelSelector: vi.fn(),
    onRestartServer: vi.fn(),
    onStopServer: vi.fn(),
    onLoadModel: vi.fn(),
    onUnloadWarmModel: vi.fn(),
    onSaveSettings: vi.fn(),
    onSettingsDraftChange: vi.fn(),
    onShowRemoteTestChange: vi.fn(),
    onTestModelIdChange: vi.fn(),
    recentEvents: [],
    onOpenActivity: vi.fn(),
    copyText: vi.fn(),
    ...rest,
  } as unknown as ServerOverviewProps;
}

describe("ServerOverview", () => {
  it("says nothing about the network while the server is local only", () => {
    expect(renderToStaticMarkup(<ServerOverview {...props()} />)).not.toContain("Open to your network");
  });

  it("warns that anyone on the network with the key can use the server once LAN access is on", () => {
    const html = renderToStaticMarkup(<ServerOverview {...props({ lan: true })} />);
    expect(html).toContain("Open to your network");
    expect(html).toContain("Anyone on your network who has the API key");
    expect(html).not.toContain("without it");
    expect(renderToStaticMarkup(<ServerOverview {...props({ lan: true, requireKey: false })} />)).toContain("without it");
  });

  it("names the server secret one way and says the agent token is another", () => {
    const html = renderToStaticMarkup(<ServerOverview {...props()} />);
    expect(html).toContain("Require the API key");
    expect(html).not.toContain("API token");
    expect(html).toContain("Agents use a separate token");
    // The port tile no longer reads "Port 8961 / Active" beside a tile called Active.
    expect(html.match(/>Active</g)?.length ?? 0).toBe(1);
  });
});
