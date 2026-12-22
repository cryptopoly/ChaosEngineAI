/**
 * Whether the Music screens have their lists (M24). `useMusicRuntime` reads the catalog and the runtime once, when the
 * backend comes up; when that failed the Studio said "Loading the music models…" for good and Music Models said there
 * were none. A screen that opens without its lists asks for them itself, and offers "Try again" when that fails.
 */
import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import "./musicStudio.css";

export type MusicListsState = "loading" | "failed" | "ready";

export function useMusicLists(ready: boolean, backendOnline: boolean, refreshMusicData: () => Promise<unknown>) {
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!backendOnline || ready) setFailed(false); // the next start of the backend is a new try
    if (!backendOnline || ready || failed) return undefined;
    let left = false;
    // It settles once every list has answered or failed, and never says which: a list still missing then has failed.
    void refreshMusicData().finally(() => { if (!left) setFailed(true); });
    return () => { left = true; };
  }, [backendOnline, ready, failed, refreshMusicData]);
  const retry = useCallback(() => setFailed(false), []);
  const state: MusicListsState = ready ? "ready" : failed ? "failed" : "loading";
  return { state, retry };
}

/** The sentence and the button for a list that could not be read; it goes inside a paragraph. */
export function MusicListsFailed({ onRetry }: { onRetry: () => void }) {
  const { t } = useTranslation("errors");
  const { t: tCommon } = useTranslation("common");
  return (
    <>
      <span role="alert">{t("musicModelsFailed", { defaultValue: "The music models could not be loaded." })}</span>
      <span className="button-row music-lists__retry">
        <button type="button" className="secondary-button" onClick={onRetry}>
          {tCommon("actions.tryAgain", { defaultValue: "Try again" })}
        </button>
      </span>
    </>
  );
}
