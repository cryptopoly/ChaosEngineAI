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
  const [step, setStep] = useState<"loading" | "failed" | "retrying">("loading");
  useEffect(() => {
    if (!backendOnline || ready) setStep("loading"); // the next start of the backend is a new try
    if (!backendOnline || ready || step === "failed") return undefined;
    let left = false;
    // It settles once every list has answered or failed, and never says which: a list still missing then has failed.
    void refreshMusicData().finally(() => { if (!left) setStep("failed"); });
    return () => { left = true; };
  }, [backendOnline, ready, step, refreshMusicData]);
  const retry = useCallback(() => setStep("retrying"), []);
  // A new try stays "failed" until the lists are there, so the button that was pressed keeps its place and the focus.
  const state: MusicListsState = ready ? "ready" : step === "loading" ? "loading" : "failed";
  return { state, retrying: step === "retrying", retry };
}

/** The sentence and the button for a list that could not be read; it goes inside a paragraph. */
export function MusicListsFailed({ retrying, onRetry }: { retrying: boolean; onRetry: () => void }) {
  const { t } = useTranslation("errors");
  const { t: tStudio } = useTranslation("studio");
  const { t: tCommon } = useTranslation("common");
  return (
    <>
      {retrying ? (
        <span role="status">{tStudio("musicStudio.loading", { defaultValue: "Loading the music models…" })}</span>
      ) : (
        <span role="alert">{t("musicModelsFailed", { defaultValue: "The music models could not be loaded." })}</span>
      )}
      <span className="button-row music-lists__retry">
        <button type="button" className="secondary-button" aria-disabled={retrying} onClick={retrying ? undefined : onRetry}>
          {tCommon("actions.tryAgain", { defaultValue: "Try again" })}
        </button>
      </span>
    </>
  );
}
