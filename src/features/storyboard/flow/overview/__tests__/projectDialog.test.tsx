import { isValidElement, type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

vi.mock("../../../../../hooks/useDialogFocus", () => ({ useDialogFocus: () => undefined }));
vi.mock("../audioModels", async (original) => ({ ...(await original<object>()), useAudioModels: () => null }));

const fetchFilmSizes = vi.hoisted(() => vi.fn());
vi.mock("../../../../../api/storyboardLead", async (original) => ({ ...(await original<object>()), fetchFilmSizes }));

import { mountHook } from "../../../__tests__/hookRunner";
import { FilmAdviceContext, FilmModelAdvice } from "../../../FilmModelAdvice";
import { FormatFields } from "../../../FormatFields";
import { ProjectDialog } from "../../../ProjectDialog";

type El = ReactElement<Record<string, unknown>>;
const all = (node: unknown, match: (el: El) => boolean): El[] => Array.isArray(node) ? node.flatMap((child) => all(child, match))
  : isValidElement(node) ? [...(match(node as El) ? [node as El] : []), ...all((node as El).props.children, match)] : [];

fetchFilmSizes.mockResolvedValue({ model: null, modelId: null, resolutions: {} });

describe("New project", () => {
  it("asks the backend what each size takes, again for another clips model, and never for a film of own files (SF-07)", async () => {
    const answer = { model: "LTX-2.5", modelId: "ltx", resolutions: { "1440p": { level: "wontfit", needGb: 59.2 } } };
    fetchFilmSizes.mockClear();
    fetchFilmSizes.mockResolvedValue(answer);
    const dialog = mountHook(() => ProjectDialog({
      mode: "create", busy: false, error: null, videoModels: [{ id: "wan", name: "Wan" }], onSubmit: vi.fn(), onCancel: vi.fn(),
    }) as El);
    const fields = () => all(dialog.now, (el) => el.type === FormatFields)[0].props;
    expect(fields().sizes).toBeNull();
    await vi.waitFor(() => expect(fields().sizes).toEqual(answer));
    const [clips] = all(dialog.now, (el) => el.type === "select" && renderToStaticMarkup(el).includes('value="wan"'));
    (clips.props.onChange as (event: unknown) => void)({ target: { value: "wan" } });
    (fields().onAspect as (aspect: string) => void)("9:16");
    await vi.waitFor(() => expect(fetchFilmSizes.mock.calls).toEqual([["16:9", 24, null], ["9:16", 24, "wan"]]));
    dialog.unmount();

    fetchFilmSizes.mockClear();
    const own = mountHook(() => ProjectDialog({
      mode: "create", initialTemplate: "editor", busy: false, error: null, onSubmit: vi.fn(), onCancel: vi.fn(),
    }) as El);
    await Promise.resolve();
    expect(fetchFilmSizes).not.toHaveBeenCalled();
    expect(all(own.now, (el) => el.type === FormatFields)[0].props.sizes).toBeUndefined();
    own.unmount();
  });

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

  it("says under the picker that a chosen model is larger than all the memory, for pictures and for clips", async () => {
    const row = (id: string, name: string) => ({ id, name, availableLocally: true, fit: { status: "wont-fit", needGb: 90.2, usableGb: 48, overTotal: true } });
    const advice = { image: [row("huge", "Huge Pictures")], video: [row("vast", "Vast Clips")] };
    const dialog = mountHook(() => ProjectDialog({
      mode: "create", busy: false, error: null, imageModels: advice.image, videoModels: advice.video, onSubmit: vi.fn(), onCancel: vi.fn(),
    }) as El);
    const said = () => all(dialog.now, (el) => el.type === FilmModelAdvice)
      .map((el) => renderToStaticMarkup(<FilmAdviceContext.Provider value={advice}>{el}</FilmAdviceContext.Provider>));
    for (const html of said()) expect(html).not.toContain("cannot run on this computer");
    for (const id of ["huge", "vast"]) {
      const [select] = all(dialog.now, (el) => el.type === "select" && renderToStaticMarkup(el).includes(`value="${id}"`));
      (select.props.onChange as (event: unknown) => void)({ target: { value: id } });
      await Promise.resolve();
    }
    const [pictures, clips] = said();
    expect(pictures).toContain("Huge Pictures is downloaded, but it cannot run on this computer: it takes about 90.2 GB");
    expect(clips).toContain("Vast Clips is downloaded, but it cannot run on this computer: it takes about 90.2 GB");
    dialog.unmount();
  });

  it("asks only for the name on Rename", () => {
    const html = renderToStaticMarkup(<ProjectDialog mode="rename" initialName="Fox" busy={false} error={null} onSubmit={vi.fn()} onCancel={vi.fn()} />);
    expect(html).not.toContain(">No music</option>");
    expect(html).not.toContain(">Writer<");
  });
});
