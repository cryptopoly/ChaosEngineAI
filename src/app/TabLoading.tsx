/** In place of a tab whose file is not here yet: nothing for a moment, then a quiet line; Try again when it failed. */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import type { TabId } from "../types";
import { loadTabView } from "./tabViews";

/** A load shorter than this shows nothing at all. */
const QUIET_MS = 200;

export function TabLoading({ tab, onLoaded }: { tab: TabId; onLoaded: () => void }) {
  const { t } = useTranslation("common");
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState<"blank" | "loading" | "failed">("blank");

  useEffect(() => {
    let left = false;
    setState("blank");
    const quiet = setTimeout(() => setState("loading"), QUIET_MS);
    void (async () => {
      try {
        await loadTabView(tab);
        if (!left) onLoaded();
      } catch {
        // A browser may answer the second import of a file that failed from memory. Then only the page itself, loaded
        // again, helps; not while it cannot be reached, or the window would end on the browser's own error page.
        const reachable = attempt > 0 && (await fetch(window.location.href).then((page) => page.ok, () => false));
        if (left) return;
        if (reachable) window.location.reload();
        else setState("failed");
      } finally {
        clearTimeout(quiet);
      }
    })();
    return () => {
      left = true;
      clearTimeout(quiet);
    };
  }, [tab, attempt, onLoaded]);

  if (state !== "failed") {
    return <p className="muted-text" role="status">{state === "loading" ? t("status.loading", { defaultValue: "Loading…" }) : null}</p>;
  }
  return (
    <div>
      <div className="callout error" role="alert">
        <p>{t("tabLoad.failed", { defaultValue: "This page could not be loaded." })}</p>
        <div className="button-row">
          <button className="secondary-button" type="button" onClick={() => setAttempt((n) => n + 1)}>
            {t("actions.tryAgain", { defaultValue: "Try again" })}
          </button>
        </div>
      </div>
    </div>
  );
}
