import { act } from "react-dom/test-utils";
import { Children, isValidElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";

import { renderHook, stubPage } from "../../hooks/__tests__/renderHook";
import { TensorfoldLaunchControl } from "../TensorfoldLaunchControl";
import type { TensorfoldLaunchInfo } from "../tensorfoldSupport";

afterEach(() => vi.unstubAllGlobals());

/** What a click on the "i" button calls. */
function infoClick(node: ReactNode): (() => void) | undefined {
  for (const child of Children.toArray(node)) {
    if (!isValidElement<{ className?: string; onClick?: () => void; children?: ReactNode }>(child)) continue;
    const { className, onClick, children } = child.props;
    const found = className === "cache-strategy-info-btn" ? onClick : infoClick(children);
    if (found) return found;
  }
  return undefined;
}

/** The control before and after a click on "i": its details open from a state of its own. */
async function opened(state: Partial<TensorfoldLaunchInfo>): Promise<{ closed: string; status: string }> {
  stubPage();
  const launch: TensorfoldLaunchInfo = {
    available: false, extras: [], support: { tier: "tested", repo: "a/model", minMemoryGb: null, vision: false }, ...state,
  };
  const shown = await renderHook(() =>
    TensorfoldLaunchControl({ launch, speculativeDecoding: false, onSpeculativeChange: () => undefined }));
  const closed = renderToStaticMarkup(shown.now);
  await act(async () => infoClick(shown.now)!());
  const status = /Status:<\/span><span>(.*?)<\/span>/.exec(renderToStaticMarkup(shown.now))![1];
  await shown.close();
  return { closed, status };
}

describe("the details of the TensorFold control", () => {
  const gone = "TensorFold no longer works: the Python it was installed with is gone. Click Install TensorFold to set it up again.";

  it("say that its Python is gone, not that it was never installed", async () => {
    const { closed, status } = await opened({ reason: "said by the backend" });
    expect(status).toBe(gone);
    expect(closed.split(gone)).toHaveLength(2); // the warning that needs no click
    expect(closed).not.toContain("Status:");
  });

  it("say what each other state is", async () => {
    expect((await opened({})).status).toBe("Not installed. Click Install TensorFold: it downloads the program for this Mac and checks it.");
    expect((await opened({ native: true })).status).toContain("it downloads and checks the native binary");
    expect((await opened({ available: true, version: "1.4.7", reason: "of an earlier check" })).status).toBe(
      "Installed (1.4.7) — active when speculative decoding is ticked.");
  });
});
