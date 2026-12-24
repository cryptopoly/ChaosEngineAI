import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";

import { AcceleratorCard } from "../../components/AcceleratorCard";
import { ACCELERATOR_CATALOG, isAcceleratorShownOnHost, isPlatformCompatible } from "../../components/acceleratorCatalog";
import { installPipPackage, refreshCapabilities } from "../../api";
import type { NativeBackendStatus } from "../../types/server";
import type { SystemStats } from "../../types/system";

/**
 * The Diagnostics tab's "Boost Pack" section (FU-056 Phase 6).
 *
 * Single panel listing every CUDA-side accelerator the catalog
 * registers, with current install state + one-click install. The
 * "everything in one place" surface for users who want to see the
 * full accelerator landscape; per-feature surfaces (Phases 3-5)
 * inherit the same ``AcceleratorCard`` component but show only the
 * accelerators relevant to that tab.
 *
 * State ownership
 * ---------------
 * This panel self-probes capabilities on mount (``refreshCapabilities``
 * hits ``/api/setup/refresh-capabilities``) and re-probes after each
 * successful install so the Installed pills flip without a parent
 * refetch. Per-accelerator install state lives in ``installStates``
 * keyed by ``pipPackage`` — the card itself stays stateless beyond
 * its "log expanded" toggle.
 *
 * The panel hides entries that can't run on the current host
 * (``showIncompatible`` is false). Windows / Linux users no longer
 * see MLX / mlx-video / MTPLX cards they can never install, and
 * Apple Silicon users no longer see CUDA-only accelerators. Per-FU-056
 * platform-filtering policy: don't grey out unrecoverable options,
 * just hide them.
 */

export interface AcceleratorsBoostPackProps {
  /** Set false until the backend health check has cleared.
   * Capabilities fetch needs the backend up. */
  backendOnline: boolean;
  /** The host (``workspace.system``). A row whose hardware the host lacks
   * is hidden: no CUDA rows on a Mac or on a PC without an NVIDIA GPU, no
   * Apple Silicon rows on Windows or Linux. Without it every row shows. */
  hostSystem?: Pick<SystemStats, "platform" | "arch" | "gpuVramTotalGb">;
}

interface InstallState {
  installing: boolean;
  error: string | null;
  output: string | null;
}

const EMPTY_INSTALL_STATE: InstallState = {
  installing: false,
  error: null,
  output: null,
};

export function AcceleratorsBoostPack({ backendOnline, hostSystem }: AcceleratorsBoostPackProps) {
  const { t } = useTranslation("common");
  const [capabilities, setCapabilities] = useState<NativeBackendStatus | null>(null);
  const [capError, setCapError] = useState<string | null>(null);
  const [installStates, setInstallStates] = useState<Record<string, InstallState>>({});

  const probe = useCallback(async () => {
    if (!backendOnline) return;
    try {
      const next = await refreshCapabilities();
      // ``refreshCapabilities`` returns a generic ``Record`` because
      // it serves several consumers; the FU-056 Phase 1 fields are
      // optional on ``NativeBackendStatus`` so this cast is safe even
      // when the backend is older than the frontend.
      setCapabilities(next as unknown as NativeBackendStatus);
      setCapError(null);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setCapError(message);
    }
  }, [backendOnline]);

  useEffect(() => {
    if (backendOnline) {
      void probe();
    }
  }, [backendOnline, probe]);

  const handleInstall = useCallback(
    async (pipPackage: string) => {
      // Guard against double-clicks on the same accelerator. Other
      // accelerators can still install concurrently — the backend's
      // ``/api/setup/install-package`` endpoint serialises pip writes
      // for us at the OS-FS layer.
      const existing = installStates[pipPackage];
      if (existing?.installing) return;

      setInstallStates((prev) => ({
        ...prev,
        [pipPackage]: { installing: true, error: null, output: null },
      }));

      try {
        const result = await installPipPackage(pipPackage);
        if (result.ok) {
          setInstallStates((prev) => ({
            ...prev,
            [pipPackage]: {
              installing: false,
              error: null,
              output: result.output ?? null,
            },
          }));
          await probe();
        } else {
          setInstallStates((prev) => ({
            ...prev,
            [pipPackage]: {
              installing: false,
              error: t("acceleratorsBoostPack.installFailed", { defaultValue: "Install command exited non-zero." }),
              output: result.output ?? null,
            },
          }));
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        setInstallStates((prev) => ({
          ...prev,
          [pipPackage]: {
            installing: false,
            error: message,
            output: null,
          },
        }));
      }
    },
    [installStates, probe, t],
  );

  // Catalog order, minus the rows this host cannot run (hardware, or native Windows). A PC without an NVIDIA card has
  // none, and then there is no table to click Install in (MS-16).
  const rows = ACCELERATOR_CATALOG.filter((meta) => isAcceleratorShownOnHost(meta, hostSystem)
    && (!capabilities || isPlatformCompatible(meta, capabilities)));
  if (rows.length === 0) return null;

  return (
    <section className="accelerators-boost-pack" style={{ marginTop: 18 }}>
      <header className="accelerators-boost-pack-header">
        <h3 style={{ margin: 0, fontSize: "0.98rem", fontWeight: 600 }}>
          {t("acceleratorsBoostPack.title", { defaultValue: "Boost Pack" })}
        </h3>
        <p className="muted-text" style={{ margin: "4px 0 0", fontSize: "0.84rem" }}>
          {t("acceleratorsBoostPack.description", {
            defaultValue: "Optional add-ons that speed up image, video and chat work. Click Install on the rows that run on this computer.",
          })}
        </p>
      </header>

      {capError ? (
        <p
          className="muted-text"
          style={{ color: "var(--red-2)", margin: "8px 0 0", fontSize: "0.82rem" }}
        >
          {t("acceleratorsBoostPack.capError", { error: capError, defaultValue: "Could not read accelerator capabilities: {error}" })}
        </p>
      ) : null}

      {!backendOnline ? (
        <p className="muted-text" style={{ margin: "8px 0 0", fontSize: "0.82rem" }}>
          {t("acceleratorsBoostPack.backendOffline", { defaultValue: "The backend is not answering, so what is installed cannot be read. It fills in when the backend is back." })}
        </p>
      ) : null}

      <table className="accelerators-boost-pack-table" style={{ width: "100%", marginTop: 10, borderCollapse: "collapse" }}>
        <thead>
          <tr style={{ borderBottom: "1px solid rgba(var(--tint-rgb), 0.06)", fontSize: "0.76rem", color: "var(--muted)" }}>
            <th style={{ padding: "6px 10px", textAlign: "left", fontWeight: 500 }}>{t("acceleratorsBoostPack.columns.accelerator", { defaultValue: "Accelerator" })}</th>
            <th style={{ padding: "6px 10px", textAlign: "left", fontWeight: 500 }}>{t("acceleratorsBoostPack.columns.size", { defaultValue: "Size" })}</th>
            <th style={{ padding: "6px 10px", textAlign: "left", fontWeight: 500 }}>{t("acceleratorsBoostPack.columns.platform", { defaultValue: "Platform" })}</th>
            <th style={{ padding: "6px 10px", textAlign: "right", fontWeight: 500 }}>{t("acceleratorsBoostPack.columns.status", { defaultValue: "Status" })}</th>
            <th style={{ padding: "6px 10px", textAlign: "right", fontWeight: 500 }}>{t("acceleratorsBoostPack.columns.action", { defaultValue: "Action" })}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((meta) => {
            const state = installStates[meta.pipPackage] ?? EMPTY_INSTALL_STATE;
            return (
              <AcceleratorCard
                key={meta.id}
                meta={meta}
                capabilities={capabilities}
                checking={!capabilities && !capError}
                variant="row"
                installing={state.installing}
                installError={state.error}
                installOutput={state.output}
                onInstall={handleInstall}
              />
            );
          })}
        </tbody>
      </table>
    </section>
  );
}
