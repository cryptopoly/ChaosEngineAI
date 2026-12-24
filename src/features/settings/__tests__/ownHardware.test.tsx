import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("../../../api", () => ({
  installPipPackage: vi.fn(),
  refreshCapabilities: vi.fn(),
  installCudaTorch: vi.fn(),
  reextractRuntime: vi.fn(),
}));

import { AcceleratorsBoostPack } from "../AcceleratorsBoostPack";
import { DiagnosticsRecoveryActions } from "../DiagnosticsRecoveryActions";

const MAC = { platform: "Darwin", arch: "arm64", gpuVramTotalGb: null };

describe("Boost Pack (MS-16)", () => {
  it("is left out on a computer that none of its rows is for", () => {
    const pack = <AcceleratorsBoostPack backendOnline hostSystem={{ platform: "Windows", arch: "AMD64", gpuVramTotalGb: null }} />;
    expect(renderToStaticMarkup(pack)).toBe("");
  });

  it("says that it checks, without an Install button, until the first answer is there", () => {
    const html = renderToStaticMarkup(<AcceleratorsBoostPack backendOnline hostSystem={MAC} />);
    expect(html).toContain('data-accelerator-id="dflash-mlx"');
    expect(html).toContain("Checking…");
    expect(html).not.toContain("Not installed");
    expect(html).not.toContain("<button");
  });
});

describe("Install CUDA torch", () => {
  const actions = (nvidia: boolean) => renderToStaticMarkup(
    <DiagnosticsRecoveryActions os={{ system: "Linux", machine: "x86_64" }} nvidia={nvidia} backendOnline
      onRestartServer={() => undefined} busyAction={null} onRefresh={async () => undefined} />,
  );

  it("is offered on a PC with an NVIDIA card, and on no other", () => {
    expect(actions(true)).toContain("CUDA torch");
    expect(actions(false)).not.toContain("CUDA torch");
  });
});
