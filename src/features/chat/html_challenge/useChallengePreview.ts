/**
 * The HTML Challenge slots' stream boxes and preview frames: following each stream to its newest line, the page
 * colour each preview reports, and game keys passed into the preview a slot last had (moved out of HtmlChallengeTab,
 * B1408).
 */
import { type KeyboardEvent as ReactKeyboardEvent, useEffect, useRef, useState } from "react";
import type { CompareTarget } from "../CompareView";
import {
  type ChallengeSlot,
  type ChallengeSlotState,
  emptyPreviewBackgrounds,
  emptyStreamAtBottom,
  isCompareTarget,
} from "../htmlChallengeHelpers";
import { isEditableKeyboardTarget, isPreviewGameKey } from "./htmlChallengeTabHelpers";
import { newStickyScroll, stickToBottom, updateStickyScroll, type StickyScroll } from "../../../utils/stickyScroll";

const emptyRefs = <T,>(): Record<CompareTarget, T | null> => ({ a: null, b: null, c: null, d: null });

export function useChallengePreview(
  slots: ChallengeSlot[],
  slotStates: Record<CompareTarget, ChallengeSlotState>,
  expandedHtmlSlot: CompareTarget | null,
) {
  const [streamAtBottom, setStreamAtBottom] = useState<Record<CompareTarget, boolean>>(emptyStreamAtBottom);
  // Per-slot computed background colour reported by the iframe so the frame
  // shell margin matches the page theme (no white margin on dark pages, no
  // dark margin on light pages).
  const [previewBackgrounds, setPreviewBackgrounds] = useState<Record<CompareTarget, string | null>>(
    emptyPreviewBackgrounds,
  );
  const streamSticky = useRef<Record<string, StickyScroll>>({});
  const streamRefs = useRef(emptyRefs<HTMLPreElement>());
  const frameRefs = useRef(emptyRefs<HTMLIFrameElement>());
  const frameShellRefs = useRef(emptyRefs<HTMLDivElement>());
  const activePreviewSlotRef = useRef<CompareTarget | null>(null);

  useEffect(() => {
    function handlePreviewBackground(event: MessageEvent) {
      const data = event.data as {
        __htmlChallengePreviewBackground?: boolean;
        slotId?: unknown;
        color?: unknown;
      } | null;
      if (!data?.__htmlChallengePreviewBackground) return;
      if (!isCompareTarget(data.slotId) || typeof data.color !== "string") return;
      const target = data.slotId;
      const color = data.color;
      setPreviewBackgrounds((current) => current[target] === color ? current : { ...current, [target]: color });
    }
    window.addEventListener("message", handlePreviewBackground);
    return () => window.removeEventListener("message", handlePreviewBackground);
  }, []);

  useEffect(() => {
    // Follow state lives in a ref (see utils/stickyScroll): content growth
    // never ends the follow, only the user scrolling up does.
    const handles = slots
      .filter((slot) => streamSticky.current[slot.id]?.stuck ?? true)
      .map((slot) => requestAnimationFrame(() => scrollStreamToBottom(slot.id)));
    return () => handles.forEach((handle) => cancelAnimationFrame(handle));
  }, [slots, slotStates, streamAtBottom]);

  useEffect(() => {
    function handleWindowPreviewKey(event: KeyboardEvent) {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (!isPreviewGameKey(event) || isEditableKeyboardTarget(event.target)) return;
      const target = expandedHtmlSlot ?? activePreviewSlotRef.current;
      if (!target) return;
      const shell = frameShellRefs.current[target];
      if (shell && event.target instanceof Node && shell.contains(event.target)) return;
      event.preventDefault();
      sendPreviewKey(target, event);
    }

    window.addEventListener("keydown", handleWindowPreviewKey);
    window.addEventListener("keyup", handleWindowPreviewKey);
    return () => {
      window.removeEventListener("keydown", handleWindowPreviewKey);
      window.removeEventListener("keyup", handleWindowPreviewKey);
    };
  }, [expandedHtmlSlot]);

  function handleStreamScroll(target: CompareTarget) {
    const element = streamRefs.current[target];
    if (!element) return;
    const sticky = (streamSticky.current[target] ??= newStickyScroll());
    const atBottom = updateStickyScroll(element, sticky);
    setStreamAtBottom((current) => current[target] === atBottom ? current : { ...current, [target]: atBottom });
  }

  function scrollStreamToBottom(target: CompareTarget) {
    const element = streamRefs.current[target];
    if (!element) return;
    stickToBottom(element, (streamSticky.current[target] ??= newStickyScroll()));
    setStreamAtBottom((current) => current[target] ? current : { ...current, [target]: true });
  }

  function attachStream(target: CompareTarget, element: HTMLPreElement | null) {
    streamRefs.current[target] = element;
  }

  function attachFrame(target: CompareTarget, element: HTMLIFrameElement | null) {
    frameRefs.current[target] = element;
  }

  function attachFrameShell(target: CompareTarget, element: HTMLDivElement | null) {
    frameShellRefs.current[target] = element;
  }

  function markPreviewActive(target: CompareTarget) {
    activePreviewSlotRef.current = target;
  }

  function focusPreviewFrame(target: CompareTarget) {
    markPreviewActive(target);
    const frame = frameRefs.current[target];
    if (!frame) return;
    frame.focus();
    try {
      frame.contentWindow?.focus();
    } catch {
      // Sandboxed frames can reject focus in some WebView builds.
    }
  }

  function sendPreviewKey(target: CompareTarget, event: KeyboardEvent | ReactKeyboardEvent<HTMLElement>) {
    const frame = frameRefs.current[target];
    if (!frame?.contentWindow) return;
    const keyCodes = event as unknown as { keyCode?: number; which?: number };
    frame.contentWindow.postMessage({
      __htmlChallengePreviewKey: true,
      type: event.type,
      key: event.key,
      code: event.code,
      keyCode: keyCodes.keyCode ?? 0,
      which: keyCodes.which ?? keyCodes.keyCode ?? 0,
      repeat: event.repeat,
      altKey: event.altKey,
      ctrlKey: event.ctrlKey,
      metaKey: event.metaKey,
      shiftKey: event.shiftKey,
    }, "*");
  }

  function forwardPreviewKey(target: CompareTarget, event: ReactKeyboardEvent<HTMLElement>) {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    markPreviewActive(target);
    if (isPreviewGameKey(event)) {
      event.preventDefault();
    }
    sendPreviewKey(target, event);
  }

  return {
    streamAtBottom,
    setStreamAtBottom,
    previewBackgrounds,
    setPreviewBackgrounds,
    handleStreamScroll,
    scrollStreamToBottom,
    attachStream,
    attachFrame,
    attachFrameShell,
    markPreviewActive,
    focusPreviewFrame,
    forwardPreviewKey,
  };
}
