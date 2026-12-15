/**
 * Follow one project's lead (D0230) and act on it. The lead's turns run in the backend, so this hook only polls:
 * every 2 s while the lead works, every 10 s otherwise, 5 s after a failed read (the backend restarting). Leaving
 * the project, opening Chat or reloading the window therefore cannot cut a turn: the next read shows where it is.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchLead, freshLead, grantLead, messageLead, startLead, stopLead,
  type LeadGrant, type LeadSnapshot,
} from "../../../api/storyboardLead";
import type { ChatMessage } from "../../../types";

export const LEAD_ACTIVE_POLL_MS = 2000;
export const LEAD_IDLE_POLL_MS = 10000;
const RETRY_MS = 5000;

export function leadIsBusy(lead: LeadSnapshot | null): boolean {
  return Boolean(lead && (lead.turn.running || lead.kept?.length || (lead.run && lead.run.state !== "stopped")));
}

/** What stays in a reply box once `sent` has gone: whatever was typed while it was being sent. */
export function afterSend(now: string, sent: string): string {
  return now.startsWith(sent) ? now.slice(sent.length).trimStart() : now;
}

const defaultApi = { fetchLead, startLead, stopLead, messageLead, grantLead, freshLead };

export interface UseLeadResult {
  lead: LeadSnapshot | null;
  messages: ChatMessage[];
  busy: boolean;
  error: string | null;
  start: (grant: LeadGrant, hours: number) => Promise<boolean>;
  /** "Do the rest for me": the rest's run, renders approved for `hours` (a stopped one carries on). */
  doTheRest: (hours: number) => Promise<boolean>;
  stop: () => Promise<boolean>;
  send: (text: string) => Promise<boolean>;
  grant: (grant: LeadGrant, hours: number) => Promise<boolean>;
  fresh: () => Promise<boolean>;
  clearError: () => void;
}

export function useLead(projectId: string, enabled: boolean, onProjectChanged?: () => void, api = defaultApi): UseLeadResult {
  const [lead, setLead] = useState<LeadSnapshot | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const have = useRef(0);
  const changed = useRef(onProjectChanged);
  const wasBusy = useRef(false);
  // Bumped after an action, so the next read comes at the working pace at once.
  const [kick, setKick] = useState(0);
  useEffect(() => {
    changed.current = onProjectChanged;
  }, [onProjectChanged]);
  useEffect(() => {
    // Another project: nothing of the last one's thread may show while the first read is on its way.
    have.current = 0;
    wasBusy.current = false;
    setMessages([]);
    setLead(null);
    setError(null);
  }, [projectId]);

  const take = useCallback((next: LeadSnapshot) => {
    if (next.projectId !== projectId) return;
    if (next.messages) {
      have.current = next.messages.length;
      setMessages(next.messages);
    }
    setLead(next);
    // The lead edits the project and makes takes: reload it when a reply lands and when the work ends.
    const nowBusy = leadIsBusy(next);
    if (next.messages || (wasBusy.current && !nowBusy)) changed.current?.();
    wasBusy.current = nowBusy;
  }, [projectId]);

  useEffect(() => {
    if (!enabled) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const poll = async () => {
      let wait = RETRY_MS;
      try {
        const next = await api.fetchLead(projectId, have.current);
        if (stopped) return;
        take(next);
        wait = leadIsBusy(next) ? LEAD_ACTIVE_POLL_MS : LEAD_IDLE_POLL_MS;
      } catch {
        // the backend is restarting: ask again
      }
      if (!stopped) timer = setTimeout(() => void poll(), wait);
    };
    if (kick) timer = setTimeout(() => void poll(), LEAD_ACTIVE_POLL_MS);
    else void poll();
    return () => {
      stopped = true;
      if (timer) clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId, enabled, take, kick]);

  const act = useCallback(async (call: () => Promise<LeadSnapshot>): Promise<boolean> => {
    setBusy(true);
    setError(null);
    try {
      take(await call());
      return true;
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      return false;
    } finally {
      setBusy(false);
      setKick((n) => n + 1);
    }
  }, [take]);

  return {
    lead: lead && lead.projectId === projectId ? lead : null,
    messages,
    busy,
    error,
    start: (grant, hours) => act(() => api.startLead(projectId, grant, hours)),
    doTheRest: (hours) => act(() => api.startLead(projectId, "auto", hours, "rest")),
    stop: () => act(() => api.stopLead(projectId)),
    send: (text) => act(() => api.messageLead(projectId, text)),
    grant: (grant, hours) => act(() => api.grantLead(projectId, grant, hours)),
    fresh: () => act(async () => {
      have.current = 0;
      return api.freshLead(projectId);
    }),
    clearError: () => setError(null),
  };
}
