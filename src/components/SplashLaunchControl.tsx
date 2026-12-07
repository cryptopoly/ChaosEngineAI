import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { getSplashInstallStatus, getSplashStatus, setSplashEnabled, startSplashInstall, type SplashJobState, type SplashStatus } from "../api";

/** Name patterns of the families Splash serves; mirrors ``FAMILIES`` in backend_service/inference/_splash.py. */
const SPLASH_FAMILIES: ReadonlyArray<[string, RegExp]> = [
  ["Qwen4-35B-A3B", /qwen-?4-35b-a3b/],
  ["Qwen3.8-Flash-Next", /qwen-?3\.8-flash-next/],
  ["Qwen3.8-27B", /qwen-?3\.8-27b/],
  ["Qwen3.6-35B-A3B", /qwen-?3\.6-35b-a3b/],
  ["Qwen3.5-122B-A10B", /qwen-?3\.5-122b-a10b|ornith-1\.5-122b/],
  ["Flint", /(^|[/_-])flint([/_.-]|$)/],
  ["Inkling-2-Mini", /inkling-?2-mini/],
];

/** The Splash family of a GGUF checkpoint, or null (draft models never match). */
export function splashFamilyFor(...names: Array<string | null | undefined>): string | null {
  const text = names.filter(Boolean).join(" ").toLowerCase();
  if (!text || /dflash|dspark|eagle/.test(text)) return null;
  return SPLASH_FAMILIES.find(([, pattern]) => pattern.test(text))?.[0] ?? null;
}

interface SplashLaunchControlProps {
  family: string;
  /** The shared speculative-decoding flag: on routes this GGUF to Splash once it is installed. */
  speculativeDecoding: boolean;
  onSpeculativeChange: (enabled: boolean) => void;
}

/**
 * Launch-settings block for Splash (D0219): a Mac engine with DFlash 2 drafting for a few Qwen-family GGUFs.
 * Installing it is the opt-in; with speculative decoding on, the backend then loads these GGUFs on Splash
 * instead of llama.cpp, and falls back to llama.cpp if Splash cannot start.
 */
export function SplashLaunchControl({ family, speculativeDecoding, onSpeculativeChange }: SplashLaunchControlProps) {
  const { t } = useTranslation("runtime");
  const [status, setStatus] = useState<SplashStatus | null>(null);
  const [job, setJob] = useState<SplashJobState | null>(null);
  const [expanded, setExpanded] = useState(false);

  const refresh = useCallback(() => {
    getSplashStatus().then(setStatus).catch(() => setStatus(null));
  }, []);
  useEffect(refresh, [refresh]);

  const running = job != null && !job.done;
  useEffect(() => {
    if (!running) return undefined;
    const timer = window.setInterval(() => {
      getSplashInstallStatus()
        .then((next) => {
          setJob(next);
          if (next.done) {
            refresh();
            if (next.phase === "done") onSpeculativeChange(true);
          }
        })
        .catch(() => undefined);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [running, refresh, onSpeculativeChange]);

  if (!status?.platformSupported) return null;
  const installed = status.installed;

  return (
    <>
      <div className="check-row">
        <label
          className="check-row"
          style={{ margin: 0 }}
          title={t("splash.tooltip", {
            defaultValue:
              "Splash: a Mac engine with DFlash 2 drafting and its own Metal kernels. With speculative decoding on, this GGUF loads on Splash instead of llama.cpp.",
          })}
        >
          <input
            type="checkbox"
            checked={speculativeDecoding && installed && status.enabled}
            disabled={!installed}
            onChange={(event) => {
              const on = event.target.checked;
              setSplashEnabled(on)
                .then((next) => {
                  setStatus(next);
                  // Unticking leaves speculative decoding on, so llama.cpp still drafts.
                  if (on) onSpeculativeChange(true);
                })
                .catch(() => undefined);
            }}
          />
          <span>{t("splash.label", { defaultValue: "Splash (DFlash 2)" })}</span>
        </label>
        {!installed ? (
          <button
            type="button"
            className="cache-strategy-install-btn"
            disabled={running}
            onClick={() => {
              startSplashInstall()
                .then(setJob)
                .catch((error: unknown) =>
                  setJob({ id: "splash-install", phase: "error", message: "", percent: 0, error: String(error), done: true }),
                );
            }}
          >
            {running
              ? t("splash.installing", { defaultValue: "Installing..." })
              : t("splash.installButton", { defaultValue: "Install Splash" })}
          </button>
        ) : null}
        <button
          type="button"
          className="cache-strategy-info-btn"
          onClick={() => setExpanded((open) => !open)}
          title={t("splash.aboutTitle", { defaultValue: "About Splash" })}
        >
          i
        </button>
      </div>
      {running ? (
        <p className="muted-text" style={{ margin: "4px 0" }}>
          {job.message} {job.percent > 0 ? `(${Math.round(job.percent)} %)` : ""}
        </p>
      ) : null}
      {job?.phase === "error" && job.error ? (
        <p className="warning-text" style={{ margin: "4px 0" }}>
          {job.error}
        </p>
      ) : null}
      {expanded ? (
        <div className="cache-strategy-info">
          <p>
            {t("splash.body", {
              defaultValue:
                "Splash serves {family} with a DFlash 2 draft model and Metal kernels written for it, often two to three times llama.cpp's speed on this model. It uses the draft model downloaded beside your models when there is one, otherwise it downloads it once. Replies can differ slightly from llama.cpp's. Untick it to load on llama.cpp instead. If Splash cannot start, the model also loads on llama.cpp.",
              family,
            })}
          </p>
          <div className="cache-strategy-meta">
            <span className="cache-strategy-meta-label">{t("splash.requiresLabel", { defaultValue: "Requires:" })}</span>
            <span>
              {t("splash.requiresBody", {
                defaultValue: "An Apple M3 or newer on macOS 26.4 or later. A one-time download of about 120 MB (Splash {version}).",
                version: status.pinnedVersion,
              })}
            </span>
          </div>
        </div>
      ) : null}
    </>
  );
}
