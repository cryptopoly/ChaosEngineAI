/** In place of a tab whose file is not here yet: nothing for a moment, then a quiet line; Try again when it failed. When
 * only loading the whole window again can help, it says so and leaves that to the person: a reply under way ends with it. */
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import type { TabId } from "../types";
import { loadTabView } from "./tabViews";

/** A load shorter than this shows nothing at all. */
const QUIET_MS = 200;

export function TabLoading({ tab, onLoaded }: { tab: TabId; onLoaded: () => void }) {
  const { t } = useTranslation("common");
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState<"blank" | "loading" | "failed" | "reload">("blank");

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
        if (!left) setState(reachable ? "reload" : "failed");
      } finally {
        clearTimeout(quiet);
      }
    })();
    return () => {
      left = true;
      clearTimeout(quiet);
    };
  }, [tab, attempt, onLoaded]);

  if (state === "blank" || state === "loading") {
    return <p className="muted-text" role="status">{state === "loading" ? t("status.loading", { defaultValue: "Loading…" }) : null}</p>;
  }
  return (
    <div>
      <div className="callout error" role="alert">
        <p>
          {state === "reload"
            ? t("tabLoad.reload", { defaultValue: "This page still cannot be loaded. Loading the whole window again may help, but it stops a reply under way, and text you have not sent or saved is lost." })
            : t("tabLoad.failed", { defaultValue: "This page could not be loaded." })}
        </p>
        <div className="button-row">
          {/* Try again keeps its place: the second click of a double click must not load the window again. */}
          <button className="secondary-button" type="button" onClick={() => setAttempt((n) => n + 1)}>
            {t("actions.tryAgain", { defaultValue: "Try again" })}
          </button>
          {state === "reload" ? (
            <button className="secondary-button" type="button" onClick={() => window.location.reload()}>
              {t("tabLoad.reloadWindow", { defaultValue: "Load the window again" })}
            </button>
          ) : null}
        </div>
      </div>
    </div>
  );
}
