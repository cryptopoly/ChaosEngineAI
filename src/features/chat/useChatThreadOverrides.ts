import { useCallback, useEffect, useState } from "react";
import type { ChatSession, ChatThinkingMode, SamplerOverrides } from "../../types";
import { readKvStrategyOverride, writeKvStrategyOverride, type KvStrategyOverride } from "./kvStrategyOverride";
import { readSamplerOverrides, writeSamplerOverrides } from "./samplerOverrides";

/**
 * The per-thread values the composer's Settings and thinking control edit: temperature override, reasoning
 * effort, sampler overrides and the KV strategy override. Each is kept in localStorage under the thread's id,
 * the same keys useChat reads when it builds the stream payload. Extracted from ChatTab.tsx unchanged.
 */
export type EffortLevel = "low" | "medium" | "high";

export function useChatThreadOverrides(
  activeChat: ChatSession | undefined,
  thinkingMode: ChatThinkingMode,
  onThinkingModeChange: (mode: ChatThinkingMode) => void,
) {
  // Per-thread temperature override (Phase 1.10). Persisted in
  // localStorage keyed by session id so the chip survives navigation
  // between threads. useChat reads the same key when assembling the
  // stream payload — see readTemperatureOverride() in useChat.ts.
  const tempOverrideKey = activeChat ? `chat.tempOverride.${activeChat.id}` : null;
  const [temperatureOverride, setTemperatureOverride] = useState<number | null>(() => {
    if (!tempOverrideKey || typeof window === "undefined") return null;
    try {
      const raw = window.localStorage.getItem(tempOverrideKey);
      if (raw == null) return null;
      const parsed = parseFloat(raw);
      return Number.isFinite(parsed) ? parsed : null;
    } catch {
      return null;
    }
  });
  useEffect(() => {
    if (!tempOverrideKey) {
      setTemperatureOverride(null);
      return;
    }
    try {
      const raw = window.localStorage.getItem(tempOverrideKey);
      if (raw == null) { setTemperatureOverride(null); return; }
      const parsed = parseFloat(raw);
      setTemperatureOverride(Number.isFinite(parsed) ? parsed : null);
    } catch {
      setTemperatureOverride(null);
    }
  }, [tempOverrideKey]);
  const handleTemperatureOverrideChange = useCallback((value: number | null) => {
    setTemperatureOverride(value);
    if (!tempOverrideKey) return;
    try {
      if (value == null) {
        window.localStorage.removeItem(tempOverrideKey);
      } else {
        window.localStorage.setItem(tempOverrideKey, String(value));
      }
    } catch {
      // localStorage may be unavailable; override still applies to current render
    }
  }, [tempOverrideKey]);

  // Phase 1.12: reasoning effort level (Off | Low | Med | High). Stored
  // alongside thinkingMode so a session can independently track "Off"
  // vs Low/Medium/High. useChat reads the same key when assembling
  // stream payloads.
  const effortKey = activeChat ? `chat.reasoningEffort.${activeChat.id}` : null;
  const [reasoningEffort, setReasoningEffort] = useState<EffortLevel>(() => {
    if (!effortKey || typeof window === "undefined") return "medium";
    try {
      const raw = window.localStorage.getItem(effortKey);
      if (raw === "low" || raw === "medium" || raw === "high") return raw;
    } catch {
      // ignore
    }
    return "medium";
  });
  useEffect(() => {
    if (!effortKey) {
      setReasoningEffort("medium");
      return;
    }
    try {
      const raw = window.localStorage.getItem(effortKey);
      if (raw === "low" || raw === "medium" || raw === "high") setReasoningEffort(raw);
      else setReasoningEffort("medium");
    } catch {
      setReasoningEffort("medium");
    }
  }, [effortKey]);
  const handleEffortChange = useCallback((level: EffortLevel) => {
    setReasoningEffort(level);
    if (effortKey) {
      try {
        window.localStorage.setItem(effortKey, level);
      } catch {
        // ignore
      }
    }
    if (thinkingMode !== "auto") {
      onThinkingModeChange("auto");
    }
  }, [effortKey, thinkingMode, onThinkingModeChange]);
  const handleEffortOff = useCallback(() => {
    if (thinkingMode !== "off") {
      onThinkingModeChange("off");
    }
  }, [thinkingMode, onThinkingModeChange]);

  // Phase 2.2: per-thread sampler overrides (top_p, top_k, min_p,
  // repeat_penalty, seed, mirostat). Persisted to localStorage; read
  // back when the thread changes. useChat reads the same key when
  // assembling stream payloads — single source of truth.
  const [samplerOverrides, setSamplerOverridesState] = useState<SamplerOverrides>(() =>
    readSamplerOverrides(activeChat?.id),
  );
  useEffect(() => {
    setSamplerOverridesState(readSamplerOverrides(activeChat?.id));
  }, [activeChat?.id]);
  const handleSamplerOverridesChange = useCallback((overrides: SamplerOverrides) => {
    setSamplerOverridesState(overrides);
    writeSamplerOverrides(activeChat?.id, overrides);
  }, [activeChat?.id]);

  // Phase 3.2: per-thread KV strategy override. Same persistence shape
  // as sampler overrides — useChat reads the same key when assembling
  // the stream payload, so this is the single source of truth.
  const [kvStrategyOverride, setKvStrategyOverrideState] = useState<KvStrategyOverride | null>(() =>
    readKvStrategyOverride(activeChat?.id),
  );
  useEffect(() => {
    setKvStrategyOverrideState(readKvStrategyOverride(activeChat?.id));
  }, [activeChat?.id]);
  const handleKvStrategyOverrideChange = useCallback((override: KvStrategyOverride | null) => {
    setKvStrategyOverrideState(override);
    writeKvStrategyOverride(activeChat?.id, override);
  }, [activeChat?.id]);

  return {
    temperatureOverride,
    handleTemperatureOverrideChange,
    reasoningEffort,
    handleEffortChange,
    handleEffortOff,
    samplerOverrides,
    handleSamplerOverridesChange,
    kvStrategyOverride,
    handleKvStrategyOverrideChange,
  };
}
