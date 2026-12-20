import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchJson } from "../../api";
import { Panel } from "../../components/Panel";

/** One row of GET /api/adapters (backend_service/helpers/finetuning.py `_read_adapter_meta`). */
export interface Adapter {
  name: string;
  path: string;
  base_model: string;
  created?: string;
  size_bytes: number;
}

interface FineTuningTabProps {
  backendOnline: boolean;
}

export function AdapterCard({ adapter }: { adapter: Adapter }) {
  const { t } = useTranslation("common");
  return (
    <div
      style={{
        border: "1px solid var(--border)",
        borderRadius: 8,
        padding: 12,
        background: "var(--panel-alt)",
        overflowWrap: "anywhere",
      }}
    >
      <div style={{ fontWeight: 600, color: "var(--muted-strong)", marginBottom: 4 }}>{adapter.name}</div>
      <div style={{ fontSize: 12, color: "var(--muted)" }}>{t("fineTuning.adapterBase", { value: adapter.base_model, defaultValue: "Base: {value}" })}</div>
      <div style={{ fontSize: 12, color: "var(--muted)" }}>{t("fineTuning.adapterSize", { value: ((adapter.size_bytes ?? 0) / 1048576).toFixed(1), defaultValue: "Size: {value} MB" })}</div>
      {adapter.created ? (
        <div style={{ fontSize: 11, color: "var(--muted)", marginTop: 4 }}>{t("fineTuning.adapterCreated", { value: adapter.created, defaultValue: "Created: {value}" })}</div>
      ) : null}
    </div>
  );
}

export function FineTuningTab({ backendOnline }: FineTuningTabProps) {
  const { t } = useTranslation("common");
  const [adapters, setAdapters] = useState<Adapter[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [trainingStatus, setTrainingStatus] = useState<string | null>(null);

  useEffect(() => {
    if (!backendOnline) return;
    setLoadError(null);
    fetchJson<{ adapters?: Adapter[] }>("/api/adapters")
      .then((data) => {
        setAdapters(data.adapters ?? []);
        setLoading(false);
      })
      .catch((error: unknown) => {
        setLoadError(error instanceof Error ? error.message : String(error));
        setLoading(false);
      });
  }, [backendOnline]);

  useEffect(() => {
    if (!backendOnline) return;
    fetchJson<{ status?: string | null }>("/api/finetuning/status")
      .then((data) => setTrainingStatus(data.status ?? null))
      .catch(() => {});
  }, [backendOnline]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <Panel
        title={t("panels.loraAdapters", { defaultValue: "LoRA Adapters" })}
        subtitle={loading || loadError ? undefined : t("panels.loraAdaptersFound", {
          count: adapters.length,
          defaultValue: "{{count}} adapters found",
        })}
      >
        {loading && !backendOnline ? (
          <p className="muted-text">{t("fineTuning.offline", { defaultValue: "The backend is offline. Adapters are listed when it is back." })}</p>
        ) : loading ? (
          <p className="muted-text">{t("fineTuning.loadingAdapters", { defaultValue: "Loading adapters..." })}</p>
        ) : loadError ? (
          <p className="muted-text" role="alert">{t("fineTuning.loadError", { message: loadError, defaultValue: "Could not load the adapter list: {message}" })}</p>
        ) : adapters.length === 0 ? (
          <div style={{ padding: 24, textAlign: "center" }}>
            <p className="muted-text" style={{ marginBottom: 8 }}>{t("fineTuning.noAdapters", { defaultValue: "No LoRA adapters found." })}</p>
            <p style={{ color: "var(--muted)", fontSize: 12 }}>
              {t("fineTuning.noAdaptersHint", { defaultValue: "Adapter folders (with adapter_config.json) inside your model folders are listed here." })}
            </p>
          </div>
        ) : (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(280px, 1fr))", gap: 12, padding: 8 }}>
            {adapters.map((adapter) => (
              <AdapterCard key={adapter.path} adapter={adapter} />
            ))}
          </div>
        )}
      </Panel>

      {/* No training backend exists yet (POST /api/finetuning/start answers 501): one panel says so, in place of
          the planned three steps and a Start button that could not be pressed (UX declutter phase 8). */}
      <Panel
        title={t("fineTuning.trainingTitle", { defaultValue: "Training" })}
        subtitle={trainingStatus && trainingStatus !== "idle" ? trainingStatus : t("fineTuning.notAvailable", { defaultValue: "Not available in this version" })}
      >
        <p className="muted-text">
          {t("fineTuning.notBuiltBody", {
            defaultValue: "Training is not built yet: this page only lists the adapters it finds on disk, and an adapter cannot be applied to a model yet.",
          })}
        </p>
      </Panel>
    </div>
  );
}
