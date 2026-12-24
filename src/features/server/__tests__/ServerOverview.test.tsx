import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { mountHook } from "../../storyboard/__tests__/hookRunner";
import { clientModelName } from "../clientModelName";
import { ServerOverview, type ServerOverviewProps } from "../ServerOverview";
import { usePortField } from "../usePortField";

function props(over: Partial<ServerOverviewProps> & { lan?: boolean; requireKey?: boolean } = {}): ServerOverviewProps {
  const { lan = false, requireKey = true, ...rest } = over;
  const draft = { preferredServerPort: 8961, allowRemoteConnections: lan, requireApiAuth: requireKey };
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
    apiKeyRequired: requireKey,
    settingsDraft: draft,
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

  it("the API key card says whether the key is required now, by the saved setting (AA-22)", () => {
    const required = "Required as Authorization: Bearer";
    const open = "Not required at the moment";
    const on = renderToStaticMarkup(<ServerOverview {...props()} />);
    expect(on).toContain(required);
    expect(on).not.toContain(open);
    const off = renderToStaticMarkup(<ServerOverview {...props({ requireKey: false })} />);
    expect(off).toContain(open);
    expect(off).not.toContain(required);
    // Unticked and not saved yet: the server still asks for the key.
    const unsaved = { ...props().settingsDraft, allowRemoteConnections: true, requireApiAuth: false };
    const html = renderToStaticMarkup(<ServerOverview {...props({ settingsDraft: unsaved })} />);
    expect(html).toContain(required);
    expect(html).not.toContain("without it");
    // It says what saving them would do, before they are saved.
    const warning = "With the network settings below, anyone on your network can use this server without the API key.";
    expect(html).toContain(warning);
    expect(renderToStaticMarkup(<ServerOverview {...props({ lan: true })} />)).not.toContain(warning);
    // Open now, and both unticked: the settings below close it.
    const closing = { ...unsaved, allowRemoteConnections: false };
    expect(renderToStaticMarkup(<ServerOverview {...props({ lan: true, settingsDraft: closing })} />)).not.toContain(warning);
    expect(renderToStaticMarkup(<ServerOverview {...props({ lan: true, requireKey: false })} />)).not.toContain(warning);
  });

  const active = { ref: "mlx-community/Qwen3-8B-4bit", name: "Qwen3 8B", engine: "mlx", warm: true, active: true };
  const warm = { ref: "/models/small.gguf", name: "Small 3B", engine: "llama.cpp", warm: true, active: false };

  it("counts as warm only the models beside the active one (AA-22)", () => {
    expect(renderToStaticMarkup(<ServerOverview {...props({ warmModels: [active] })} />)).toContain("0 warm");
    expect(renderToStaticMarkup(<ServerOverview {...props({ warmModels: [active, warm] })} />)).toContain("1 warm");
  });

  it("names a model as a client has to send it: never by a folder of this computer (AA-25)", () => {
    expect(clientModelName(active)).toBe("mlx-community/Qwen3-8B-4bit");
    for (const ref of ["/models/small.gguf", "~/models/small.gguf", "C:\\models\\small.gguf", "d:/models/small.gguf", "\\\\nas\\small.gguf"]) {
      expect(clientModelName({ ref, name: "Small 3B" })).toBe("Small 3B");
    }
    const html = renderToStaticMarkup(<ServerOverview {...props({ warmModels: [warm] })} />);
    expect(html).toContain("model id: Small 3B");
    expect(html).not.toContain("/models/small.gguf");
  });
});

describe("the port field (AA-25)", () => {
  const field = (start = 8876) => {
    let port = start;
    const sent: number[] = [];
    const hook = mountHook(() => usePortField(port, (next) => { port = next; sent.push(next); }));
    const type = async (text: string) => { hook.now.type(text); await Promise.resolve(); };
    return { hook, sent, type };
  };

  it("keeps what is typed, also while the field is empty, and hands on only a port the server can use", async () => {
    const { hook, sent, type } = field();
    expect(hook.now.text).toBe("8876");
    for (const text of ["", "9", "99", "994"]) {
      await type(text);
      expect(hook.now.text).toBe(text);
      expect(hook.now.usable).toBe(false);
    }
    await type("9945");
    expect(hook.now).toMatchObject({ text: "9945", usable: true });
    expect(sent).toEqual([9945]);
    for (const text of ["70000", "80", "99.5"]) {
      await type(text);
      expect(hook.now.usable).toBe(false);
    }
    expect(sent).toEqual([9945]);
  });

  it("writes a usable port plainly when the field is left, and keeps an unusable one in sight", async () => {
    const { hook, type } = field();
    await type("09945");
    hook.now.leave();
    await Promise.resolve();
    expect(hook.now.text).toBe("9945");
    await type("99");
    hook.now.leave();
    await Promise.resolve();
    expect(hook.now).toMatchObject({ text: "99", usable: false });
  });
});
