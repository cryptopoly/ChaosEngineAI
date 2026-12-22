import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { emptyLaunchPreferences } from "../../defaults";
import modelLaunchModal from "../ModelLaunchModal.tsx?raw";
import { SpeculativeDecodingToggles } from "../SpeculativeDecodingToggles";
import { tensorfoldLaunchInfoFor } from "../tensorfoldSupport";

const render = (speculativeDecoding: boolean) =>
  renderToStaticMarkup(
    <SpeculativeDecodingToggles
      settings={{ ...emptyLaunchPreferences, speculativeDecoding }}
      onChange={() => undefined}
      expandedInfo={null}
      onExpandedInfoChange={() => undefined}
      isGgufBackend
      dflashSupport={{ enabled: false, reason: null, ddtreeAvailable: false } as never}
      dflashInstalled={false}
      canInstallDflashForModel={false}
      mtplxSupersedesDflash={false}
      showDflashInstallTerminal={false}
      tensorfoldShown={false}
      tensorfoldActive={false}
      totalMemoryGb={64}
      isAppleSilicon={false}
      ggufSpecSupported
      ggufMtpModelSupported={false}
    />,
  );

describe("SpeculativeDecodingToggles prose note (B0134)", () => {
  it("says speculative decoding can slow prose while it is on", () => {
    expect(render(true)).toContain("On stories and other free prose it can be slower");
  });

  it("says nothing while it is off", () => {
    expect(render(false)).not.toContain('data-testid="speculative-prose-note"');
  });
});

describe("an engine whose Python an app update took away", () => {
  const reason = "said by the backend";
  const engines = (state: { available?: boolean; reason?: string | null; installing?: boolean; expanded?: boolean }) => {
    const { available = false, installing = false, expanded = false } = state;
    const info = { available, reason: state.reason, supportedModels: ["a/model"], exclusiveModels: [] };
    const shown = (engine: "mtplx" | "tensorfold") =>
      renderToStaticMarkup(
        <SpeculativeDecodingToggles
          settings={emptyLaunchPreferences}
          onChange={() => undefined}
          expandedInfo={expanded ? "mtplx" : null}
          onExpandedInfoChange={() => undefined}
          isGgufBackend={false}
          dflashSupport={{ enabled: false, reason: null, ddtreeAvailable: false } as never}
          dflashInstalled={false}
          canInstallDflashForModel={false}
          mtplxSupersedesDflash
          showDflashInstallTerminal={false}
          tensorfoldShown={engine === "tensorfold"}
          tensorfoldActive={engine === "tensorfold" && available}
          tensorfoldInfo={engine === "tensorfold" ? tensorfoldLaunchInfoFor({ info }, ["a/model"]) : null}
          installingTensorfold={installing}
          mtplxInfo={engine === "mtplx" ? { available, modelSupported: true, reason: state.reason } : undefined}
          installingMtplx={installing}
          totalMemoryGb={64}
          isAppleSilicon
          ggufSpecSupported={false}
          ggufMtpModelSupported={false}
        />,
      );
    return { MTPLX: shown("mtplx"), TensorFold: shown("tensorfold") };
  };
  const gone = (engine: string) => `${engine} no longer works: the Python it was installed with is gone.`;

  it("says so beside the install button", () => {
    for (const [engine, html] of Object.entries(engines({ reason }))) expect(html).toContain(gone(engine));
  });

  it("does not call it never installed in its details", () => {
    const html = engines({ reason, expanded: true }).MTPLX;
    expect(html.split(gone("MTPLX"))).toHaveLength(3);
    expect(html).not.toContain("Not installed");
  });

  it("says nothing of it otherwise", () => {
    for (const state of [{ reason: null }, {}, { reason, available: true }, { reason, installing: true }])
      for (const html of Object.values(engines(state))) expect(html).not.toContain("no longer works");
  });

  it("gets the reason from the system state in the launch dialog", () => {
    expect(modelLaunchModal).toContain("reason: mtplxSystemInfo.reason");
  });
});
