/**
 * The list of storyboard projects with what a card shows. Read on mount, when the window becomes visible again,
 * and every 10 s while it is visible, so a project an agent just made shows up without a reload; unchanged
 * projects are not read again (the list reports their revision).
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { getStoryboardProject, listStoryboardProjects } from "../../api";
import { fetchLeadStatuses } from "../../api/storyboardLead";
import type { StoryboardGuide, StoryboardProject, StoryboardTimeline } from "../../types";
import { mapWithLimit, projectRecency, sortByRecent } from "./storyboardLogic";

/** How many project files are read at once when the list opens. */
export const PROJECT_READ_LIMIT = 3;
/** How often the visible list looks for changes. */
export const LIST_REFRESH_MS = 10_000;

/** Cards already read this session, kept while the project is still at the revision the list reports. */
const readCards = new Map<string, { revision: number; card: ProjectCardData }>();

export function clearProjectCardCache(): void {
  readCards.clear();
}

export interface ProjectCardData {
  id: string;
  name: string;
  project: StoryboardProject | null;
  timeline: StoryboardTimeline | null;
  /** Set when the project could not be read (its folder moved or its file is damaged). */
  error: string | null;
  recency: number;
  createdAt: number;
  /** Length of the film in seconds. */
  seconds: number;
  /** The film has been exported since its last change (the guide's Export stage is done). */
  exported?: boolean;
  /** What the project's run ("Do the rest for me") is doing, when it has one that is not idle. */
  lead?: LeadCardWord;
  /** A render being made or paused (design review M2): its step and how far it is. */
  render?: CardRender | null;
}

/** A render on a project card: pictures or clips, being made or paused, `n` of `total` made. */
export interface CardRender {
  step: "pictures" | "clips";
  state: "making" | "paused";
  n: number;
  total: number;
}

/** The render the guide's step bar marks as being made or paused, if any (`stages.py`, short `making` / `paused`). */
export function renderOf(guide: Pick<StoryboardGuide, "stages"> | null | undefined): CardRender | null {
  const stage = guide?.stages.stages.find((s) => (s.id === "pictures" || s.id === "clips") && (s.short?.code === "making" || s.short?.code === "paused"));
  if (!stage || !stage.short) return null;
  return { step: stage.id as CardRender["step"], state: stage.short.code as CardRender["state"], n: stage.short.n ?? 0, total: stage.short.total ?? 0 };
}

export type LeadCardWord = "working" | "needsYou" | "paused";

/**
 * The one status word on a project's card (D0230). A run that needs the owner goes first; then a render being made or
 * paused, as the step bar says it (run 2: a run's card read "Doing the rest" all through its pictures and clips);
 * then the run's own word (working, stopped); else a film is exported, ready to start (a brief and nothing made yet)
 * or in progress.
 */
export function cardStatus(card: Pick<ProjectCardData, "exported" | "lead"> & Partial<Pick<ProjectCardData, "project" | "render">>): LeadCardWord | "exported" | "ready" | "byHand" | "render" {
  if (card.lead === "needsYou") return card.lead;
  // A render being made or paused is never "By hand" (review M2): the card says what is being made.
  if (card.render) return "render";
  if (card.lead) return card.lead;
  if (card.exported) return "exported";
  // Started from a brief and nothing made yet.
  const project = card.project;
  return project?.plan?.brief?.trim() && project.shots.length === 0 ? "ready" : "byHand";
}

export function useStoryboardProjects(enabled: boolean) {
  const [cards, setCards] = useState<ProjectCardData[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const loadedOnce = useRef(false);

  const refresh = useCallback(async () => {
    if (!loadedOnce.current) setLoading(true);
    try {
      // The leads' words are read with the list; a failed read leaves the cards with their own words.
      const [rows, leads] = await Promise.all([
        listStoryboardProjects(),
        fetchLeadStatuses().catch(() => ({}) as Record<string, LeadCardWord>),
      ]);
      const loaded = await mapWithLimit(
        rows,
        PROJECT_READ_LIMIT,
        async (row): Promise<ProjectCardData> => {
          if (row.error !== undefined) {
            return { id: row.id, name: row.id, project: null, timeline: null, error: row.error, recency: 0, createdAt: 0, seconds: 0 };
          }
          const known = readCards.get(row.id);
          if (known && known.revision === row.revision) return known.card;
          try {
            const payload = await getStoryboardProject(row.id);
            const card: ProjectCardData = {
              id: row.id,
              name: payload.project.name,
              project: payload.project,
              timeline: payload.timeline,
              error: null,
              recency: projectRecency(payload.project),
              createdAt: payload.project.createdAt,
              seconds: payload.timeline?.total ?? 0,
              exported: payload.guide?.stages.stages.some((stage) => stage.id === "export" && stage.status === "done") ?? false,
              render: renderOf(payload.guide),
            };
            readCards.set(row.id, { revision: payload.project.revision, card });
            return card;
          } catch (err) {
            return {
              id: row.id,
              name: row.name,
              project: null,
              timeline: null,
              error: err instanceof Error ? err.message : String(err),
              recency: row.createdAt,
              createdAt: row.createdAt,
              seconds: 0,
            };
          }
        },
      );
      setCards(sortByRecent(loaded.map((card) => (card.lead === leads[card.id] ? card : { ...card, lead: leads[card.id] }))));
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      loadedOnce.current = true;
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!enabled) return;
    void refresh();
    let timer: ReturnType<typeof setInterval> | undefined;
    const start = () => {
      if (!timer) timer = setInterval(() => void refresh(), LIST_REFRESH_MS);
    };
    const stop = () => {
      if (timer) clearInterval(timer);
      timer = undefined;
    };
    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        void refresh();
        start();
      } else {
        stop();
      }
    };
    if (document.visibilityState !== "hidden") start();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      stop();
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [enabled, refresh]);

  return { cards, loading, error, refresh };
}
