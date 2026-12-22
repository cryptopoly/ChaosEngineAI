/**
 * Runs one hook in a real React root under Node, without a DOM package: the component draws nothing, so React only
 * needs a container it can listen on. The stand-in document also carries `visibilityState`, so a test can hide the
 * window. Call `stubPage()` before the first `renderHook()` and `vi.unstubAllGlobals()` after the test.
 */
import { createElement } from "react";
import { vi } from "vitest";

type Page = EventTarget & { visibilityState: DocumentVisibilityState };

let page: Page;

export function stubPage(): void {
  page = Object.assign(new EventTarget(), {
    visibilityState: "visible" as DocumentVisibilityState, nodeType: 9, activeElement: null,
  });
  vi.stubGlobal("document", page);
  vi.stubGlobal("window", { document: page, HTMLIFrameElement: class {}, setInterval, clearInterval });
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
}

export async function setHidden(hidden: boolean): Promise<void> {
  page.visibilityState = hidden ? "hidden" : "visible";
  await pass(0, () => page.dispatchEvent(new Event("visibilitychange")));
}

/** Moves the fake clock on (after `first`, a press on the page) and lets React take in what arrived. */
export async function pass(ms: number, first?: () => void): Promise<void> {
  const { act } = await import("react-dom/test-utils");
  await act(async () => {
    first?.();
    await vi.advanceTimersByTimeAsync(ms);
  });
}

export async function renderHook<T>(use: () => T): Promise<{ readonly now: T; close: () => Promise<void> }> {
  const { createRoot } = await import("react-dom/client");
  const { act } = await import("react-dom/test-utils");
  const container = Object.assign(new EventTarget(), {
    nodeType: 1, nodeName: "DIV", tagName: "DIV", namespaceURI: "http://www.w3.org/1999/xhtml", ownerDocument: page,
  });
  const seen: { value?: T } = {};
  const root = createRoot(container as unknown as Element);
  const Probe = () => {
    seen.value = use();
    return null;
  };
  await act(async () => root.render(createElement(Probe)));
  return {
    get now() {
      return seen.value as T;
    },
    close: () => act(async () => root.unmount()),
  };
}
