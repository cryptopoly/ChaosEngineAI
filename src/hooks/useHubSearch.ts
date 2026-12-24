/**
 * The Hugging Face side of the Chat Models search: one page of results per
 * query and order, each repo's sizes and model card loaded when something
 * needs them, and the choices made on the rows (order, kind, open rows,
 * picked quant), kept here so they survive a tab switch.
 *
 * The Hub allows 500 anonymous calls per five minutes, so typing is
 * debounced, repo details load three at a time, and a rate-limit answer
 * empties the queue until its window resets.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getHubReadme, getHubRepo, searchHub } from "../api";
import type { HubError, HubModel, HubReadme, HubRepoDetail, HubSort } from "../types";

const DEBOUNCE_MS = 300;
const CONCURRENT_DETAILS = 3;

export interface HubSearchState {
  results: HubModel[];
  /** The query these results answer ("" while there are none yet). */
  query: string;
  loading: boolean;
  loadingMore: boolean;
  hasMore: boolean;
  /** The query was a repo id or link and ``results`` is that repo. */
  exact: boolean;
  /** What Hugging Face answered so far that ``results`` leaves out. */
  leftOut: number;
  error: HubError | null;
  sort: HubSort;
  setSort: (sort: HubSort) => void;
  kind: string;
  setKind: (kind: string) => void;
  runs: string;
  setRuns: (runs: string) => void;
  loadMore: () => void;
  retry: () => void;
  /** ``null`` while loading; absent until asked for. */
  details: Record<string, HubRepoDetail | null>;
  loadDetail: (repo: string, force?: boolean) => void;
  readmes: Record<string, HubReadme | null>;
  loadReadme: (repo: string) => void;
  picked: Record<string, string>;
  pick: (repo: string, file: string) => void;
}

function failure(err: unknown): HubError {
  return { kind: "error", message: err instanceof Error ? err.message : String(err), retryAfter: null };
}

export function useHubSearch(searchInput: string, backendOnline: boolean): HubSearchState {
  const [sort, setSort] = useState<HubSort>("best");
  const [kind, setKind] = useState("all");
  const [runs, setRuns] = useState("all");
  const [page, setPage] = useState<{ query: string; results: HubModel[]; cursor: string | null; exact: boolean; leftOut: number; error: HubError | null }>(
    { query: "", results: [], cursor: null, exact: false, leftOut: 0, error: null },
  );
  const [loading, setLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [details, setDetails] = useState<Record<string, HubRepoDetail | null>>({});
  const [readmes, setReadmes] = useState<Record<string, HubReadme | null>>({});
  const [picked, setPicked] = useState<Record<string, string>>({});
  const sequence = useRef(0);
  const query = searchInput.trim();
  // "Smallest that fits" orders the most downloaded page here; the Hub cannot order by size.
  const hubSort: HubSort = sort === "smallest" ? "downloads" : sort;

  useEffect(() => {
    const mine = ++sequence.current;
    setLoadingMore(false);
    if (query.length < 2 || !backendOnline) {
      setPage({ query: "", results: [], cursor: null, exact: false, leftOut: 0, error: null });
      setLoading(false);
      return;
    }
    setLoading(true);
    const timer = window.setTimeout(() => {
      searchHub(query, hubSort)
        .then((answer) => {
          if (sequence.current !== mine) return;
          setPage({ query, results: answer.results, cursor: answer.nextCursor, exact: answer.exact, leftOut: answer.leftOut ?? 0, error: answer.error });
        })
        .catch((err: unknown) => {
          if (sequence.current !== mine) return;
          setPage({ query, results: [], cursor: null, exact: false, leftOut: 0, error: failure(err) });
        })
        .finally(() => {
          if (sequence.current === mine) setLoading(false);
        });
    }, DEBOUNCE_MS);
    return () => window.clearTimeout(timer);
  }, [query, hubSort, backendOnline, attempt]);

  const loadMore = useCallback(() => {
    if (!page.cursor || loadingMore) return;
    const mine = sequence.current;
    setLoadingMore(true);
    searchHub(page.query, hubSort, page.cursor)
      .then((answer) => {
        if (sequence.current !== mine) return;
        setPage((previous) => {
          const seen = new Set(previous.results.map((model) => model.repo));
          return {
            ...previous,
            results: [...previous.results, ...answer.results.filter((model) => !seen.has(model.repo))],
            cursor: answer.error ? previous.cursor : answer.nextCursor,
            leftOut: previous.leftOut + (answer.leftOut ?? 0),
            error: answer.error,
          };
        });
      })
      .catch((err: unknown) => {
        if (sequence.current === mine) setPage((previous) => ({ ...previous, error: failure(err) }));
      })
      .finally(() => {
        if (sequence.current === mine) setLoadingMore(false);
      });
  }, [page.cursor, page.query, hubSort, loadingMore]);

  const queue = useRef<string[]>([]);
  const known = useRef(new Set<string>());
  const running = useRef(0);
  const blockedUntil = useRef(0);

  const pump = useCallback(() => {
    while (running.current < CONCURRENT_DETAILS && queue.current.length > 0) {
      const repo = queue.current.shift() as string;
      running.current += 1;
      getHubRepo(repo)
        .catch((err: unknown): HubRepoDetail => ({ repo, info: null, quants: [], files: [], best: null, error: failure(err) }))
        .then((detail) => {
          setDetails((previous) => ({ ...previous, [repo]: detail }));
          if (!detail.error) return;
          known.current.delete(repo);
          if (detail.error.kind === "rate_limited") {
            blockedUntil.current = Date.now() + (detail.error.retryAfter ?? 60) * 1000;
            // Rows still waiting are forgotten, so they are asked for again once the window resets.
            const waiting = queue.current.splice(0);
            waiting.forEach((name) => known.current.delete(name));
            setDetails((previous) => {
              const next = { ...previous };
              waiting.forEach((name) => {
                if (next[name] === null) delete next[name];
              });
              return next;
            });
          }
        })
        .finally(() => {
          running.current -= 1;
          pump();
        });
    }
  }, []);

  const loadDetail = useCallback(
    (repo: string, force = false) => {
      if (!force && (known.current.has(repo) || Date.now() < blockedUntil.current)) return;
      known.current.add(repo);
      setDetails((previous) => (previous[repo] && !previous[repo]?.error ? previous : { ...previous, [repo]: null }));
      if (!queue.current.includes(repo)) {
        // A row someone is looking at goes to the front.
        if (force) queue.current.unshift(repo);
        else queue.current.push(repo);
      }
      pump();
    },
    [pump],
  );

  const readmeAsked = useRef(new Set<string>());
  const loadReadme = useCallback((repo: string) => {
    if (readmeAsked.current.has(repo)) return;
    readmeAsked.current.add(repo);
    setReadmes((previous) => ({ ...previous, [repo]: null }));
    getHubReadme(repo)
      .catch((err: unknown): HubReadme => ({ repo, markdown: "", truncated: false, error: failure(err) }))
      .then((readme) => {
        if (readme.error) readmeAsked.current.delete(repo);
        setReadmes((previous) => ({ ...previous, [repo]: readme }));
      });
  }, []);

  const pick = useCallback((repo: string, file: string) => setPicked((previous) => ({ ...previous, [repo]: file })), []);
  const retry = useCallback(() => {
    blockedUntil.current = 0;
    setAttempt((value) => value + 1);
  }, []);

  const current = page.query !== "" && query.length >= 2;
  return useMemo(
    () => ({
      results: current ? page.results : [],
      query: current ? page.query : "",
      loading,
      loadingMore,
      hasMore: current && Boolean(page.cursor),
      exact: current && page.exact,
      leftOut: current ? page.leftOut : 0,
      error: current ? page.error : null,
      sort,
      setSort,
      kind,
      setKind,
      runs,
      setRuns,
      loadMore,
      retry,
      details,
      loadDetail,
      readmes,
      loadReadme,
      picked,
      pick,
    }),
    [current, page, loading, loadingMore, sort, kind, runs, loadMore, retry, details, loadDetail, readmes, loadReadme, picked, pick],
  );
}
