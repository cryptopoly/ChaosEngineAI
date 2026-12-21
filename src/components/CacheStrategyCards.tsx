/**
 * The launch settings' cache strategy cards: one card per strategy this model's engine can use, with its badge,
 * its "i" panel (what it does, what it needs, Install now, the install output) and the turbo binary update.
 */
import { useTranslation } from "react-i18next";
import type { StrategyInstallLog } from "../types";
import { TURBO_UPDATE_REQUEST } from "../constants/installRequests";
import { StrategyInstallTerminal } from "./StrategyInstallTerminal";
import { strategyInfoFor, type CacheStrategyOption } from "./runtimeControlsData";
import { isMemorySaverStrategy, strategyIncompatReason } from "./runtimeSupport";

interface CacheStrategyCardsProps {
  strategies: CacheStrategyOption[];
  selectedId: string;
  specActive: boolean;
  tensorfoldRuns: boolean;
  selectedBackend?: string | null;
  isGgufBackend: boolean;
  turboInstalled?: boolean;
  turboUpdateAvailable?: boolean;
  isStrategyRuntimeAvailable: (strategy: CacheStrategyOption) => boolean;
  onSelect: (strategy: CacheStrategyOption) => void;
  onInstallPackage?: (strategyId: string) => void;
  installingPackage?: string | null;
  installLogs?: Record<string, StrategyInstallLog>;
  expandedInfo: string | null;
  onExpandedInfoChange: (id: string | null) => void;
}

export function CacheStrategyCards({
  strategies,
  selectedId,
  specActive,
  tensorfoldRuns,
  selectedBackend,
  isGgufBackend,
  turboInstalled,
  turboUpdateAvailable,
  isStrategyRuntimeAvailable,
  onSelect,
  onInstallPackage,
  installingPackage,
  installLogs,
  expandedInfo,
  onExpandedInfoChange,
}: CacheStrategyCardsProps) {
  const { t } = useTranslation("runtime");
  return (
    <>
      <span className="eyebrow">{t("controls.cacheStrategy")} {specActive ? <small style={{ fontWeight: "normal", opacity: 0.6 }}> {tensorfoldRuns ? t("controls.cacheStrategyTensorfoldNote", { defaultValue: "(TensorFold manages its own KV cache)" }) : t("controls.cacheStrategyLockedNote", { defaultValue: "(locked to Native during speculative decoding)" })}</small> : null}</span>
      <div className="cache-strategy-cards">
        {strategies.map((strategy) => {
          const info = strategyInfoFor(strategy.id, t);
          const isSelected = specActive ? strategy.id === "native" : selectedId === strategy.id;
          const isExpanded = expandedInfo === strategy.id;
          const incompatReason = strategyIncompatReason(strategy.id, selectedBackend);
          const isIncompat = incompatReason != null;
          const needsTurbo = strategy.requiredLlamaBinary === "turbo";
          const turboMissing = needsTurbo && isGgufBackend && !turboInstalled;
          // Installed, but built without CUDA on a machine with an NVIDIA GPU: it runs, on the CPU only.
          const turboCpuOnly = needsTurbo && isGgufBackend && Boolean(turboInstalled) && strategy.turboCpuOnly === true;
          const runtimeAvailable = isStrategyRuntimeAvailable(strategy);
          const isDisabled = !runtimeAvailable || (specActive && strategy.id !== "native") || isIncompat || turboMissing;

          // FU-034 (2026-05-10): hide cards the user has no in-app path to
          // recover. ``isIncompat`` is a hard engine mismatch (e.g.
          // TriAttention selected on MLX) — there's no install button that
          // fixes that, so showing a disabled card with an "N/A" badge just
          // teaches the user the wrong thing. A missing turbo binary on GGUF
          // STAYS visible: this card's Install now builds it (D0167), as do
          // strategies whose backing pip package isn't installed. ``native``
          // always survives (the f16 fallback every engine speaks).
          if (strategy.id !== "native" && isIncompat) {
            return null;
          }

          return (
            <div key={strategy.id} className={`cache-strategy-card${isSelected ? " cache-strategy-card--active" : ""}${isDisabled ? " cache-strategy-card--disabled" : ""}`} title={incompatReason ?? (turboMissing ? t("strategyCard.turboMissingTooltip", { defaultValue: "Requires the llama-server-turbo binary, which is not installed." }) : undefined)}>
              <div className="cache-strategy-card-header">
                <button
                  type="button"
                  className="cache-strategy-card-select"
                  disabled={isDisabled}
                  onClick={() => onSelect(strategy)}
                >
                  <span className={`cache-strategy-radio${isSelected ? " cache-strategy-radio--checked" : ""}`} />
                  <span className="cache-strategy-card-name">
                    {strategy.name}
                    {isMemorySaverStrategy(strategy.id) ? (
                      <span
                        className="cache-strategy-role"
                        title={t("strategyRole.memorySaverTitle", {
                          defaultValue: "Shrinks the KV cache so long contexts fit in less memory. Generation is slower than Native.",
                        })}
                      >
                        {t("strategyRole.memorySaver", { defaultValue: "Memory saver" })}
                      </span>
                    ) : null}
                  </span>
                  <span
                    className={`cache-strategy-badge cache-strategy-badge--${
                      isIncompat || turboMissing || turboCpuOnly ? "warning" : runtimeAvailable ? "ready" : strategy.availabilityTone ?? "install"
                    }`}
                  >
                    {isIncompat
                      ? t("strategyCard.badgeNotApplicable", { defaultValue: "N/A" })
                      : turboMissing
                        ? t("strategyCard.badgeNoTurbo", { defaultValue: "No turbo binary" })
                        : turboCpuOnly
                          ? t("strategyCard.badgeCpuOnly", { defaultValue: "CPU-only build" })
                        : runtimeAvailable
                          ? t("strategyCard.badgeReady", { defaultValue: "Ready" })
                          : strategy.availabilityBadge ?? t("strategyCard.badgeInstall", { defaultValue: "Install" })}
                  </span>
                </button>
                {turboMissing && info && !isExpanded ? (
                  // CHAT-18: the badge says what is missing; this says where to get it (the panel has Install now).
                  <button
                    type="button"
                    className="cache-strategy-setup-link"
                    onClick={() => onExpandedInfoChange(strategy.id)}
                  >
                    {t("strategyCard.getTurbo", { defaultValue: "How to get it" })}
                  </button>
                ) : null}
                {info ? (
                  <button
                    type="button"
                    className="cache-strategy-info-btn"
                    onClick={() => onExpandedInfoChange(isExpanded ? null : strategy.id)}
                    title={t("controls.moreInfo", { defaultValue: "More info" })}
                  >
                    i
                  </button>
                ) : null}
              </div>
              {isExpanded && info ? (
                <div className="cache-strategy-info-panel">
                  <p>{info.description}</p>
                  {!runtimeAvailable && strategy.availabilityReason ? (
                    <p className="cache-strategy-status-note">{strategy.availabilityReason}</p>
                  ) : null}
                  {turboCpuOnly ? (
                    <div className="cache-strategy-status-note">
                      <p>
                        {t("strategyCard.cpuOnlyNote", {
                          defaultValue:
                            "llama-server-turbo was built without CUDA, so it lists no GPU and every token runs on the CPU. Rebuild it with the CUDA toolkit installed to use the NVIDIA GPU.",
                        })}
                      </p>
                      {onInstallPackage ? (
                        <button
                          type="button"
                          className="cache-strategy-install-btn"
                          disabled={installingPackage != null}
                          onClick={() => onInstallPackage(TURBO_UPDATE_REQUEST)}
                        >
                          {installingPackage === strategy.id
                            ? t("strategyCard.buildingTurbo", { defaultValue: "Building llama-server-turbo..." })
                            : t("strategyCard.rebuildWithCuda", { defaultValue: "Rebuild with CUDA" })}
                        </button>
                      ) : null}
                    </div>
                  ) : null}
                  <div className="cache-strategy-meta">
                    <span className="cache-strategy-meta-label">{t("controls.requiresLabel", { defaultValue: "Requires:" })}</span>
                    <span>{info.requires}</span>
                  </div>
                  {info.install ? (
                    <div className="cache-strategy-install">
                      <span className="cache-strategy-meta-label">{t("controls.installLabel", { defaultValue: "Install:" })}</span>
                      <code>{info.install}</code>
                      {info.autoInstallPackage && onInstallPackage && !runtimeAvailable ? (
                        <button
                          type="button"
                          className="cache-strategy-install-btn"
                          disabled={installingPackage != null}
                          onClick={() => onInstallPackage(strategy.id)}
                        >
                          {installingPackage === strategy.id
                            ? strategy.requiredLlamaBinary === "turbo" && isGgufBackend && !turboInstalled
                              ? t("strategyCard.buildingTurbo", { defaultValue: "Building llama-server-turbo..." })
                              : t("strategyCard.installing", { defaultValue: "Installing..." })
                            : t("strategyCard.installNow", { defaultValue: "Install now" })}
                        </button>
                      ) : (
                        <p className="cache-strategy-install-hint">{info.installHint ?? t("strategyCard.runInTerminal", { defaultValue: "Run in your terminal, then restart ChaosEngineAI." })}</p>
                      )}
                      {strategy.available && strategy.requiredLlamaBinary === "turbo" && isGgufBackend && turboUpdateAvailable && onInstallPackage ? (
                        <button
                          type="button"
                          className="cache-strategy-install-btn"
                          disabled={installingPackage != null}
                          onClick={() => onInstallPackage(TURBO_UPDATE_REQUEST)}
                        >
                          {installingPackage === strategy.id
                            ? t("strategyCard.updating", { defaultValue: "Updating..." })
                            : t("strategyCard.updateAvailable", { defaultValue: "Update available" })}
                        </button>
                      ) : null}
                      {info.autoInstallPackage || installLogs?.[strategy.id] ? (
                        <StrategyInstallTerminal
                          label={strategy.name}
                          log={installLogs?.[strategy.id]}
                        />
                      ) : null}
                    </div>
                  ) : null}
                </div>
              ) : null}
            </div>
          );
        })}
      </div>
    </>
  );
}
