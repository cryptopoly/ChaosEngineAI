import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { ProjectDialog } from "../../../ProjectDialog";

describe("New project", () => {
  it("offers every kind of model: pictures, clips, music, effects and the writer", () => {
    const html = renderToStaticMarkup(
      <ProjectDialog mode="create" busy={false} error={null} imageModels={[{ id: "klein", name: "FLUX 3 Image Klein" }]}
        videoModels={[{ id: "ltx", name: "LTX-2.3" }]} chatModels={[{ key: "qwen", label: "Qwen4-35B-A3B", repo: "q/q" }]}
        onSubmit={vi.fn()} onCancel={vi.fn()} />,
    );
    for (const label of ["Music", "Effects", "Writer"]) expect(html).toContain(`<span class="eyebrow">${label}</span>`);
    expect(html).toContain(">No music</option>");
    expect(html).toContain(">Clip sound only</option>");
    expect(html).toContain(">The loaded chat model</option>");
    expect(html).toContain(">Qwen4-35B-A3B</option>");
    expect(html).toContain("FLUX 3 Image Klein");
  });

  it("names the kinds with the step words, says when none is installed, and sums up every kind (review m3)", () => {
    const html = renderToStaticMarkup(
      <ProjectDialog mode="create" busy={false} error={null} imageModels={[{ id: "klein", name: "FLUX 3 Image Klein" }]} videoModels={[]}
        chatModels={[]} onSubmit={vi.fn()} onCancel={vi.fn()} />,
    );
    for (const label of ["Pictures", "Clips"]) expect(html).toContain(`<span class="eyebrow">${label}</span>`);
    expect(html).not.toContain("Image model");
    expect(html).not.toContain("Video model");
    // Pictures has an installed model and clips have none. Music and effects are not read yet: that is not "none".
    expect(html.match(/>Automatic \(an installed model\)</g)).toHaveLength(1);
    expect(html.match(/>Automatic \(none installed yet\)</g)).toHaveLength(1);
    expect(html).toContain("Automatic · Automatic · Automatic · Automatic · The loaded chat model");
  });

  it("asks only for the name on Rename", () => {
    const html = renderToStaticMarkup(<ProjectDialog mode="rename" initialName="Fox" busy={false} error={null} onSubmit={vi.fn()} onCancel={vi.fn()} />);
    expect(html).not.toContain(">No music</option>");
    expect(html).not.toContain(">Writer<");
  });
});
