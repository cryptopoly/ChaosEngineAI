/** The Mixer's keys, on the whole screen: play, seek, zoom, undo, and trim, nudge and remove for the chosen clip. */
import { useCallback, useEffect, useRef, type RefObject } from "react";
import type { StoryboardAudioClip, StoryboardProject, StoryboardTimeline } from "../../../types";
import type { UseStoryboardResult } from "../useStoryboard";
import {
  accumulateNudge,
  mixerKeyAction,
  nudgeArgs,
  seekedTime,
  type MixerKeyAction,
  type PendingNudge,
  type TargetKind,
} from "./mixerLogic";
import { clipSpan, trimAtPlayhead } from "./timelineGeometry";
import type { MixerPlayhead } from "./useMixerPlayhead";

const NUDGE_DEBOUNCE_MS = 250;

/** The id of the audio clip block that holds focus, if one does. */
function focusedClipIdOf(target: EventTarget | null): string | null {
  const el = target as HTMLElement | null;
  const block = el?.closest?.('.timeline__clip[data-clip-type="audio"]');
  return block?.getAttribute("data-clip-id") ?? null;
}

function targetKindOf(target: EventTarget | null): TargetKind {
  const el = target as HTMLElement | null;
  if (!el || !el.closest) return "other";
  if (el.closest("input, select, textarea, button, summary, a, [contenteditable='true']")) return "control";
  if (el.closest(".timeline__clip")) return "clip";
  return "other";
}

export function useMixerKeys({ root, story, project, timeline, selectedClip, playhead, onZoom, onRemoved, onDeselect }: {
  root: RefObject<HTMLDivElement | null>;
  story: UseStoryboardResult;
  project: StoryboardProject;
  timeline: StoryboardTimeline;
  selectedClip: StoryboardAudioClip | null;
  playhead: MixerPlayhead;
  onZoom: (direction: 1 | -1) => void;
  onRemoved: () => void;
  onDeselect: () => void;
}): void {
  const nudge = useRef<{ pending: PendingNudge; timer: ReturnType<typeof setTimeout> } | null>(null);

  // A nudge is sent as a relative change, worked out when its turn comes in the edit queue, so presses
  // sent while an earlier nudge is still on its way add to it instead of starting from the old position.
  const flushNudge = useCallback(() => {
    const queued = nudge.current;
    if (!queued) return;
    nudge.current = null;
    clearTimeout(queued.timer);
    void story.opFrom("edit_audio", (current) => nudgeArgs(current, queued.pending));
  }, [story]);
  const flushRef = useRef(flushNudge);
  flushRef.current = flushNudge;

  function nudgeClip(clipId: string, delta: number) {
    const { pending, flush } = accumulateNudge(nudge.current?.pending ?? null, clipId, delta);
    if (flush) flushNudge();
    if (nudge.current) clearTimeout(nudge.current.timer);
    nudge.current = { pending, timer: setTimeout(() => flushRef.current(), NUDGE_DEBOUNCE_MS) };
  }

  // Leaving the screen sends what is still waiting.
  useEffect(() => () => flushRef.current(), []);

  function runAction(action: MixerKeyAction) {
    switch (action.type) {
      case "toggle-play":
        if (playhead.canPlay) void playhead.toggle();
        break;
      case "seek":
        playhead.seek(seekedTime(playhead.now.current, action.deltaS, timeline.total));
        break;
      case "seek-to":
        playhead.seek(action.where === "start" ? 0 : timeline.total);
        break;
      case "nudge-clip":
        if (selectedClip) nudgeClip(selectedClip.id, action.deltaS);
        break;
      case "zoom":
        onZoom(action.direction);
        break;
      case "remove-clip":
        if (selectedClip) {
          void story.op("remove_audio", { clipId: selectedClip.id });
          onRemoved();
        }
        break;
      case "trim":
        if (selectedClip) {
          const patch = trimAtPlayhead(selectedClip, clipSpan(selectedClip, timeline, timeline.shots), playhead.now.current, action.side);
          if (patch) void story.op("edit_audio", { clipId: selectedClip.id, ...patch });
        }
        break;
      // Undo and redo run after any nudge still waiting, never before it.
      case "undo":
        flushNudge();
        void story.undo();
        break;
      case "redo":
        flushNudge();
        void story.redo();
        break;
      case "deselect":
        onDeselect();
        break;
      default:
    }
  }

  const onKey = (event: KeyboardEvent) => {
    const action = mixerKeyAction({
      key: event.key,
      shift: event.shiftKey,
      alt: event.altKey,
      mod: event.metaKey || event.ctrlKey,
      target: targetKindOf(event.target),
      selectedClipId: selectedClip?.id ?? null,
      focusedClipId: focusedClipIdOf(event.target),
      fps: project.defaults.fps,
    });
    if (!action) return;
    event.preventDefault();
    runAction(action);
  };
  const keyHandler = useRef(onKey);
  keyHandler.current = onKey;

  // Keys work anywhere on the screen, and when nothing in particular has focus.
  useEffect(() => {
    const listener = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const inside = !!target && !!root.current && root.current.contains(target);
      const idle = !target || target === document.body;
      if (!inside && !idle) return;
      if (target?.closest?.(".modal-overlay")) return;
      keyHandler.current(event);
    };
    document.addEventListener("keydown", listener);
    return () => document.removeEventListener("keydown", listener);
  }, [root]);
}
