/** M9: a run's dialog can be put away. What the dialog says about it, and when it comes back or closes by itself. */
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { mountHook } from "../../features/storyboard/__tests__/hookRunner";
import { HiddenRunPlace, HiddenRunReady, runOutOfSight, setRunHidden, useHideableRun } from "../HiddenRun";

const settle = () => new Promise((done) => setTimeout(done, 0));

type State = Parameters<typeof useHideableRun>[1];

function mount(first: Partial<State> = {}) {
  const onClose = vi.fn();
  let state: State = { show: true, busy: true, startedAt: 1, ended: false, result: true, onClose, dialog: { current: null }, ...first };
  const hook = mountHook(() => useHideableRun("image", state));
  return {
    hook,
    onClose,
    async change(next: Partial<State>) {
      state = { ...state, ...next };
      hook.rerender();
      await settle();
    },
  };
}

afterEach(() => {
  setRunHidden("image", false);
  setRunHidden("video", false);
});

describe("a run whose dialog is hidden", () => {
  it("goes on: hiding closes nothing, and Show progress opens the dialog again", async () => {
    const { hook, onClose } = mount();
    expect(hook.now.hidden).toBe(false);
    hook.now.hide();
    await settle();
    expect(hook.now.hidden).toBe(true);
    expect(onClose).not.toHaveBeenCalled();
    hook.now.open();
    await settle();
    expect(hook.now.hidden).toBe(false);
    expect(onClose).not.toHaveBeenCalled();
    hook.unmount();
  });

  it("closes the dialog when it ends well, so that the next one opens in view", async () => {
    const { hook, onClose, change } = mount();
    hook.now.hide();
    await settle();
    await change({ busy: false, startedAt: null });
    expect(onClose).toHaveBeenCalledTimes(1);
    await change({ show: false });
    await change({ show: true, busy: true, startedAt: 2 });
    expect(hook.now.hidden).toBe(false);
    hook.unmount();
  });

  it("stays when it failed or was cancelled, until the person closes it", async () => {
    const { hook, onClose, change } = mount();
    hook.now.hide();
    await settle();
    await change({ busy: false, startedAt: null, ended: true });
    expect(onClose).not.toHaveBeenCalled();
    expect(hook.now.hidden).toBe(true);
    // Try again: the same run starts anew, with its dialog.
    await change({ busy: true, startedAt: 2, ended: false });
    expect(hook.now.hidden).toBe(false);
    hook.unmount();
  });

  it("in view, a finished run keeps its dialog with the result", async () => {
    const { hook, onClose, change } = mount();
    await change({ busy: false, startedAt: null });
    expect(onClose).not.toHaveBeenCalled();
    expect(hook.now.hidden).toBe(false);
    hook.unmount();
  });
});

describe("what a screen reader is told of a hidden run", () => {
  const told = () => renderToStaticMarkup(createElement(HiddenRunReady, { kind: "image", children: "Image ready" }));
  const silent = '<p class="sr-only" aria-live="polite"></p>';

  it("that it is ready, once it ended well, until the next one starts", async () => {
    const { hook, change } = mount();
    hook.now.hide();
    await settle();
    expect(told()).toBe(silent);
    await change({ busy: false, startedAt: null });
    await change({ show: false });
    expect(told()).toBe('<p class="sr-only" aria-live="polite">Image ready</p>');
    await change({ show: true, busy: true, startedAt: 2 });
    expect(told()).toBe(silent);
    hook.unmount();
  });

  it("nothing of one that answered without a result: the page's notice says it", async () => {
    const { hook, change } = mount({ result: false });
    hook.now.hide();
    await settle();
    await change({ busy: false, startedAt: null });
    await change({ show: false });
    expect(told()).toBe(silent);
    hook.unmount();
  });

  it("nothing of one that failed, and nothing of one in view: its dialog says it", async () => {
    const { hook, change } = mount();
    await change({ busy: false, startedAt: null });
    expect(told()).toBe(silent);
    await change({ busy: true, startedAt: 2 });
    hook.now.hide();
    await settle();
    await change({ busy: false, startedAt: null, ended: true });
    await change({ show: false, ended: false });
    expect(told()).toBe(silent);
    hook.unmount();
  });
});

describe("the place for a hidden run", () => {
  it("is there only while a run of that kind is hidden", () => {
    const place = (kind: "image" | "video") => renderToStaticMarkup(createElement(HiddenRunPlace, { kind }));
    expect(place("image")).toBe("");
    setRunHidden("image", true);
    expect(place("image")).toBe("<div></div>");
    expect(place("video")).toBe("");
  });

  it("without one in front, the run is out of sight and a failure is said elsewhere", () => {
    expect(runOutOfSight("image")).toBe(false);
    setRunHidden("image", true);
    expect(runOutOfSight("image")).toBe(true);
    expect(runOutOfSight("video")).toBe(false);
  });
});
