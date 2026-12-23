/**
 * The launch settings' speculative decoding switches, each shown only where it can run: DFlash (with its install
 * and DDTree budget), TensorFold, MTPLX (Apple Silicon) and llama.cpp's own lane (MTP heads, a drafter beside the
 * GGUF, or n-gram lookup). They all bind the one `speculativeDecoding` flag.
 */
import { useTranslation } from "react-i18next";
import type { LaunchPreferences, StrategyInstallLog } from "../types";
import type { MtplxJobState, TensorfoldExtra, TensorfoldJobState } from "../api";
import { InstallLogPanel } from "./InstallLogPanel";
import { TensorfoldLaunchControl } from "./TensorfoldLaunchControl";
import { SplashLaunchControl, splashFamilyFor } from "./SplashLaunchControl";
import type { TensorfoldLaunchInfo } from "./tensorfoldSupport";
import { StrategyInstallTerminal } from "./StrategyInstallTerminal";
import type { DFlashInfo } from "./runtimeControlsData";
import { dflashPackageFor, type resolveDflashSupport } from "./runtimeSupport";

interface SpeculativeDecodingTogglesProps {
  settings: LaunchPreferences;
  onChange: <K extends keyof LaunchPreferences>(key: K, value: LaunchPreferences[K]) => void;
  expandedInfo: string | null;
  onExpandedInfoChange: (id: string | null) => void;
  selectedBackend?: string | null;
  isGgufBackend: boolean;
  dflashInfo?: DFlashInfo;
  dflashSupport: ReturnType<typeof resolveDflashSupport>;
  dflashInstalled: boolean;
  canInstallDflashForModel: boolean;
  mtplxSupersedesDflash: boolean;
  showDflashInstallTerminal: boolean;
  dflashInstallLog?: StrategyInstallLog;
  onInstallPackage?: (strategyId: string) => void;
  installingPackage?: string | null;
  tensorfoldShown: boolean;
  tensorfoldActive: boolean;
  tensorfoldInfo?: TensorfoldLaunchInfo | null;
  onInstallTensorfold?: (extras?: TensorfoldExtra[]) => void;
  installingTensorfold?: boolean;
  tensorfoldJob?: TensorfoldJobState | null;
  totalMemoryGb: number;
  isAppleSilicon: boolean;
  mtplxInfo?: { outdated?: boolean; available: boolean; modelSupported: boolean; reason?: string | null };
  onInstallMtplx?: () => void;
  installingMtplx?: boolean;
  mtplxJob?: MtplxJobState | null;
  ggufSpecSupported: boolean;
  ggufMtpModelSupported: boolean;
  /** Names of the selected checkpoint, to offer Splash for the GGUF families it serves. */
  selectedModelNames?: Array<string | null | undefined>;
}

export function SpeculativeDecodingToggles({
  settings,
  onChange,
  expandedInfo,
  onExpandedInfoChange: setExpandedInfo,
  selectedBackend,
  isGgufBackend,
  dflashInfo,
  dflashSupport,
  dflashInstalled,
  canInstallDflashForModel,
  mtplxSupersedesDflash,
  showDflashInstallTerminal,
  dflashInstallLog,
  onInstallPackage,
  installingPackage,
  tensorfoldShown,
  tensorfoldActive,
  tensorfoldInfo,
  onInstallTensorfold,
  installingTensorfold,
  tensorfoldJob,
  totalMemoryGb,
  isAppleSilicon,
  mtplxInfo,
  onInstallMtplx,
  installingMtplx,
  mtplxJob,
  ggufSpecSupported,
  ggufMtpModelSupported,
  selectedModelNames = [],
}: SpeculativeDecodingTogglesProps) {
  const { t } = useTranslation("runtime");
  const splashFamily = isGgufBackend && isAppleSilicon ? splashFamilyFor(...selectedModelNames) : null;
  const dflashAvailable = dflashSupport.enabled;
  const dflashUnavailableReason = dflashSupport.reason;
  const ddtreeAvailable = dflashSupport.ddtreeAvailable;
  const mtplxPythonGone = !mtplxInfo?.available && mtplxInfo?.reason
    ? t("mtplx.pythonGone", {
        defaultValue: "MTPLX no longer works: the Python it was installed with is gone. Click Install MTPLX to set it up again.",
      })
    : null;
  return (
    <>
        {/* FU-034 (2026-05-10): hide the DFlash toggle entirely when the
            selected model has no draft in DRAFT_MODEL_MAP, or when the
            engine is GGUF (DFlash requires MLX/vLLM). Both cases give
            the user no in-app path to recover, so a disabled checkbox
            with an "N/A" badge added confusion without value. The
            "DFlash package not installed but model would be supported"
            case stays visible — the install button gets the user to
            ready in one click. ``canInstallDflashForModel`` is True
            whenever the model is in the draft map AND the runtime gap
            is the missing pip package. */}
        {!mtplxSupersedesDflash && (dflashAvailable || canInstallDflashForModel) ? (
        <div className="check-row">
          <label
            className="check-row"
            style={{ margin: 0 }}
            title={t("dflash.tooltip", {
              defaultValue: "DFlash speculative decoding: 3-5x faster generation. At temperature 0 the reply is the same as without it.",
            })}
          >
            <input
              type="checkbox"
              checked={settings.speculativeDecoding && dflashAvailable}
              disabled={!dflashAvailable}
              onChange={(event) => {
                const enabled = event.target.checked;
                onChange("speculativeDecoding", enabled);
                if (enabled) {
                  onChange("cacheStrategy", "native");
                  onChange("cacheBits", 0);
                  onChange("fp16Layers", 0);
                }
              }}
            />
            <span>{t("dflash.label", { defaultValue: "DFlash" })}</span>
          </label>
          {!dflashInstalled && !isGgufBackend && canInstallDflashForModel && onInstallPackage ? (() => {
            // FU-056 Phase 5: pick the right pip package by backend.
            // MLX backend → ``dflash-mlx`` (Apple Silicon git+url);
            // vLLM backend → ``dflash`` (PyPI CUDA wheel). Previously
            // hard-coded to ``dflash-mlx`` which silently installed
            // the wrong package on Windows / Linux CUDA boxes.
            const pkg = dflashPackageFor(selectedBackend);
            const inFlight = installingPackage === pkg;
            return (
              <button
                type="button"
                className="cache-strategy-install-btn"
                disabled={installingPackage != null}
                onClick={() => onInstallPackage(pkg)}
              >
                {inFlight
                  ? t("dflash.installing", { defaultValue: "Installing..." })
                  : t("dflash.installButton", { defaultValue: "Install DFlash" })}
              </button>
            );
          })() : null}
          <button
            type="button"
            className="cache-strategy-info-btn"
            onClick={() => setExpandedInfo(expandedInfo === "dflash" ? null : "dflash")}
            title={t("dflash.aboutTitle", { defaultValue: "About DFlash speculative decoding" })}
          >
            i
          </button>
        </div>
        ) : null}
        {expandedInfo === "dflash" && !mtplxSupersedesDflash && (dflashAvailable || canInstallDflashForModel) ? (
          <div className="cache-strategy-info-panel" style={{ marginTop: 4 }}>
            <p>
              {t("dflash.body", {
                defaultValue:
                  "DFlash uses a small draft model to propose multiple tokens in parallel, then verifies them in a single forward pass. This gives 3-5x faster generation. At temperature 0 the reply is the same as without it. On a Mac a higher temperature has no effect with it: the reply is always the one temperature 0 gives.",
              })}
            </p>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("dflash.requiresLabel", { defaultValue: "Requires:" })}</span>
              <span>
                {t("dflash.requiresBody", {
                  defaultValue:
                    "Apple Silicon with dflash-mlx, or an NVIDIA GPU with vLLM 0.28 or newer. The model needs a draft model made for it.",
                })}
              </span>
            </div>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("dflash.currentModelLabel", { defaultValue: "Current model:" })}</span>
              <span>{dflashSupport.matchedModel
                ? t("dflash.supportedVia", { model: dflashSupport.matchedModel, defaultValue: `Supported via ${dflashSupport.matchedModel}` })
                : dflashUnavailableReason ?? t("dflash.compatibilityUnresolved", { defaultValue: "Compatibility not resolved yet." })}</span>
            </div>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("dflash.registeredTargetsLabel", { defaultValue: "Registered targets:" })}</span>
              <span>{t("dflash.targetModelsCount", { count: dflashInfo?.supportedModels?.length ?? 0, defaultValue: "{count} target models" })}</span>
            </div>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("dflash.ddtreeLabel", { defaultValue: "DDTree:" })}</span>
              <span>{ddtreeAvailable
                ? t("dflash.ddtreeAvailable", { defaultValue: "Available" })
                : t("dflash.ddtreeUnavailable", { defaultValue: "Not available yet; linear DFlash runs instead." })}</span>
            </div>
            {!dflashInstalled && canInstallDflashForModel ? (
              <div className="cache-strategy-install">
                <span className="cache-strategy-meta-label">{t("dflash.installLabel", { defaultValue: "Install:" })}</span>
                {/* Pin string mirrors pyproject.toml + scripts/stage-runtime.mjs.
                    Update all three together when bumping (FU-033 pin-sync probe
                    catches drift between the latter two). */}
                <code>./.venv/bin/python3 -m pip install "dflash-mlx @ git+https://github.com/bstnxbt/dflash-mlx.git@9ca002898b48e14c9727dec17299f497e8467870"</code>
              </div>
            ) : null}
          </div>
        ) : null}
        {showDflashInstallTerminal && !mtplxSupersedesDflash ? (
          <StrategyInstallTerminal label="DFlash" log={dflashInstallLog} />
        ) : null}
        {settings.speculativeDecoding && dflashAvailable && ddtreeAvailable && !mtplxSupersedesDflash ? (
          <div className="slider-row" style={{ marginTop: 6 }}>
            <label
              className="slider-label"
              title={t("dflash.treeBudgetTooltip", {
                defaultValue: "DDTree: tree-based speculative decoding. 0 = linear DFlash, >0 = explore multiple draft paths in parallel for higher acceptance rates.",
              })}
            >
              {t("dflash.treeBudgetLabel", { defaultValue: "Tree budget (DDTree)" })}
            </label>
            <input
              type="range"
              min={0}
              max={64}
              step={4}
              value={settings.treeBudget ?? 0}
              disabled={!ddtreeAvailable}
              onChange={(event) => onChange("treeBudget", parseInt(event.target.value, 10))}
            />
            <span className="slider-value">{settings.treeBudget ?? 0}</span>
          </div>
        ) : null}
        {/* TensorFold: exact speculative decoding for the checkpoints it serves
            (Apple Silicon only; hidden for every other model). Replaces the
            DFlash / MTPLX toggles once installed — they share this flag. */}
        {tensorfoldShown && tensorfoldInfo ? (
          <TensorfoldLaunchControl
            launch={tensorfoldInfo}
            speculativeDecoding={settings.speculativeDecoding}
            onSpeculativeChange={(enabled) => {
              onChange("speculativeDecoding", enabled);
              if (enabled) {
                onChange("cacheStrategy", "native");
                onChange("cacheBits", 0);
                onChange("fp16Layers", 0);
              }
            }}
            onInstall={onInstallTensorfold}
            installing={installingTensorfold}
            job={tensorfoldJob}
            totalMemoryGb={totalMemoryGb}
          />
        ) : null}
        {/* MTPLX: native in-model MTP speculative decoding. Apple-Silicon-only —
            the engine runs in an isolated venv at ~/.chaosengine/mtplx-venv
            and requires the MLX framework which has no Linux/Windows build.
            Hidden entirely off-platform (FU-056 follow-up): the install
            button would error + the checkbox would render disabled with no
            user-actionable recovery path. Apple Silicon hosts still need the
            model itself to advertise MTP heads (``modelSupported``) — no
            install button rescues a model without baked-in MTP heads. */}
        {isAppleSilicon && mtplxInfo?.modelSupported && !tensorfoldActive ? (
          <div className="check-row">
            <label
              className="check-row"
              style={{ margin: 0 }}
              title={t("mtplx.tooltip", {
                defaultValue: "MTPLX: native MTP speculative decoding. Uses baked-in prediction heads for ~1.8–2.2x faster generation with zero quality loss.",
              })}
            >
              <input
                type="checkbox"
                checked={settings.speculativeDecoding && (mtplxInfo?.available ?? false)}
                disabled={!mtplxInfo?.available}
                onChange={(event) => {
                  const enabled = event.target.checked;
                  onChange("speculativeDecoding", enabled);
                  if (enabled) {
                    onChange("cacheStrategy", "native");
                    onChange("cacheBits", 0);
                    onChange("fp16Layers", 0);
                  }
                }}
              />
              <span>{t("mtplx.label", { defaultValue: "MTPLX" })}</span>
            </label>
            {!mtplxInfo.available && onInstallMtplx ? (
              <button
                type="button"
                className="cache-strategy-install-btn"
                disabled={installingMtplx}
                onClick={onInstallMtplx}
              >
                {installingMtplx
                  ? t("mtplx.installing", { defaultValue: "Installing..." })
                  : t("mtplx.installButton", { defaultValue: "Install MTPLX" })}
              </button>
            ) : null}
            <button
              type="button"
              className="cache-strategy-info-btn"
              onClick={() => setExpandedInfo(expandedInfo === "mtplx" ? null : "mtplx")}
              title={t("mtplx.aboutTitle", { defaultValue: "About MTPLX speculative decoding" })}
            >
              i
            </button>
          </div>
        ) : null}
        {isAppleSilicon && mtplxInfo?.modelSupported && !tensorfoldActive && mtplxPythonGone && !installingMtplx ? (
          <p className="warning-text" style={{ margin: "4px 0" }}>{mtplxPythonGone}</p>
        ) : null}
        {/* Show terminal during install + on error. Hide on "done" so a
            completed install doesn't keep re-appearing on every modal open
            — capabilities probe already surfaces the installed state via
            the MTPLX section's status copy. */}
        {mtplxJob && mtplxJob.phase !== "idle" && mtplxJob.phase !== "done" ? (
          <InstallLogPanel job={mtplxJob} variant="mtplx" />
        ) : null}
        {isAppleSilicon && expandedInfo === "mtplx" && mtplxInfo?.modelSupported && !tensorfoldActive ? (
          <div className="cache-strategy-info-panel" style={{ marginTop: 4 }}>
            <p>
              {t("mtplx.body", {
                defaultValue:
                  "MTPLX uses baked-in Multi-Token Prediction (MTP) heads trained directly into the model. " +
                  "At inference time the heads draft 1–3 tokens per forward pass, which are verified in the same pass — " +
                  "no separate draft model needed. Gives ~1.8–2.2x faster generation with zero quality loss.",
              })}
            </p>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("mtplx.requiresLabel", { defaultValue: "Requires:" })}</span>
              <span>
                {t("mtplx.requiresBody", {
                  defaultValue: "Apple Silicon and MTPLX in its own environment (installed from this panel). The model needs built-in MTP heads (Qwen3.5, Qwen3.6, Qwen3-Coder-Next, DeepSeek V3 and R1) or a pack made for MTPLX (such as Qwen3.8, Qwen4, Inkling 2 and Bonsai 2).",
                })}
              </span>
            </div>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("mtplx.statusLabel", { defaultValue: "Status:" })}</span>
              <span>
                {mtplxInfo.available
                  ? t("mtplx.statusInstalled", { defaultValue: "Installed — active when speculative decoding is ticked." })
                  : mtplxInfo.outdated
                    ? t("mtplx.statusOutdated", { defaultValue: "Installed version is too old for current MTPLX models. Click Install MTPLX to update the isolated venv (~500 MB)." })
                    : mtplxPythonGone ?? t("mtplx.statusNotInstalled", { defaultValue: "Not installed. Click Install MTPLX to set up the isolated venv (~500 MB)." })}
              </span>
            </div>
          </div>
        ) : null}
        {/* FU-074: GGUF MTP speculative decoding (FU-047 backend). Shown
            only for a llama.cpp model whose repo carries baked-in MTP
            heads — the one spec-dec lane available on the GGUF backend
            (DFlash is MLX/vLLM-only, MTPLX is MLX-only). Binds to the
            same speculativeDecoding flag the backend reads to emit
            --spec-type draft-mtp. No cache-strategy lock: GGUF KV cache
            is orthogonal to MTP draft decode. */}
        {ggufSpecSupported ? (
          <div className="check-row">
            <label
              className="check-row"
              style={{ margin: 0 }}
              title={ggufMtpModelSupported
                ? t("ggufMtp.tooltip", {
                    defaultValue: "GGUF MTP speculative decoding: uses the model's baked-in MTP heads via llama.cpp --spec-type draft-mtp for ~1.8-2.2x faster generation with zero quality loss.",
                  })
                : t("ggufSpec.tooltip", {
                    defaultValue: "llama.cpp speculative decoding: uses a DFlash / DFlash 2 / EAGLE-3 / MTP drafter shipped beside this GGUF when present, otherwise draft-free n-gram lookup. Lossless — output is verified by the model.",
                  })}
            >
              <input
                type="checkbox"
                checked={settings.speculativeDecoding}
                onChange={(event) => onChange("speculativeDecoding", event.target.checked)}
              />
              <span>{ggufMtpModelSupported
                ? t("ggufMtp.label", { defaultValue: "GGUF MTP" })
                : t("ggufSpec.label", { defaultValue: "Speculative decoding" })}</span>
            </label>
            <button
              type="button"
              className="cache-strategy-info-btn"
              onClick={() => setExpandedInfo(expandedInfo === "ggufMtp" ? null : "ggufMtp")}
              title={t("ggufSpec.aboutTitle", { defaultValue: "About llama.cpp speculative decoding" })}
            >
              i
            </button>
          </div>
        ) : null}
        {splashFamily ? (
          <SplashLaunchControl
            family={splashFamily}
            speculativeDecoding={settings.speculativeDecoding}
            onSpeculativeChange={(enabled) => onChange("speculativeDecoding", enabled)}
          />
        ) : null}
        {expandedInfo === "ggufMtp" && ggufSpecSupported ? (
          <div className="cache-strategy-info">
            <p>
              {ggufMtpModelSupported
                ? t("ggufMtp.body", {
                    defaultValue:
                      "This GGUF ships baked-in Multi-Token Prediction (MTP) heads. llama.cpp runs them via --spec-type draft-mtp (PR #22673) — lossless speculative decoding with no separate draft model.",
                  })
                : t("ggufSpec.body", {
                    defaultValue:
                      "If the model folder has a drafter file (mtp-, dflash-, dspark- or eagle3-*.gguf — DFlash 2 drafters use the dflash- prefix), llama.cpp drafts with it. Otherwise it falls back to ngram-mod, which reuses repeated text (code edits, summaries, reasoning echoed into the answer) with no extra model. Every drafted token is verified, so output is unchanged.",
                  })}
            </p>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("ggufMtp.requiresLabel", { defaultValue: "Requires:" })}</span>
              <span>
                {t("ggufSpec.requiresBody", {
                  defaultValue: "A current llama-server, such as the one the app ships or the build it installs. Older builds fall back to standard decoding with a note.",
                })}
              </span>
            </div>
          </div>
        ) : null}
        {settings.speculativeDecoding ? (
          // B0134: on stories and other free prose the draft is mostly rejected, so each step pays a check for
          // nothing (21 to 37 tok/s against 84 plain on Qwen3-Coder-30B-A3B); code and reasoning gain.
          <p className="muted-text" style={{ margin: "4px 0" }} data-testid="speculative-prose-note">
            {t("speculativeNote.prose", {
              defaultValue:
                "Speeds up code, reasoning and replies that repeat their input. On stories and other free prose it can be slower than without it.",
            })}
          </p>
        ) : null}
    </>
  );
}
