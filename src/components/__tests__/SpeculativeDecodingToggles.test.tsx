import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { emptyLaunchPreferences } from "../../defaults";
import { SpeculativeDecodingToggles } from "../SpeculativeDecodingToggles";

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
