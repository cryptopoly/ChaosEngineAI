import { useState } from "react";
import { useTranslation } from "react-i18next";
import { getTensorfoldStatus, type TensorfoldFamilyReport } from "../api";

/** Why a family is listed: offered here, served but not offered (and why), or only on the older install. */
export function familyState(family: TensorfoldFamilyReport): "offered" | "legacy" | "notOffered" | "notServed" {
  if (family.offered) return "offered";
  if (family.legacy) return "legacy";
  return family.servedHere ? "notOffered" : "notServed";
}

/**
 * B0177: the families the installed TensorFold binary serves, read from its own report when the list is opened,
 * with the reason a listed family is not offered.
 */
export function TensorfoldFamilies({ initial = null }: { initial?: TensorfoldFamilyReport[] | null }) {
  const { t } = useTranslation("runtime");
  const [families, setFamilies] = useState<TensorfoldFamilyReport[] | null>(initial);
  const [failed, setFailed] = useState(false);

  const load = () => {
    if (families !== null) return;
    setFailed(false);
    getTensorfoldStatus()
      .then((status) => setFamilies(status.families ?? []))
      .catch(() => setFailed(true));
  };

  const word = (family: TensorfoldFamilyReport) => {
    switch (familyState(family)) {
      case "offered":
        return t("tensorfold.families.offered", { count: family.repos.length, defaultValue: "{count, plural, one {offered, # checkpoint} other {offered, # checkpoints}}" });
      case "legacy":
        return t("tensorfold.families.legacy", { defaultValue: "served by the older Python install" });
      case "notOffered":
        return t("tensorfold.families.notOffered", { defaultValue: "served by this TensorFold, not offered yet" });
      default:
        return t("tensorfold.families.notServed", { defaultValue: "not served by this TensorFold" });
    }
  };

  return (
    <details className="tensorfold-families" onToggle={(event) => { if ((event.currentTarget as HTMLDetailsElement).open) load(); }} open={initial !== null || undefined}>
      <summary>{t("tensorfold.families.title", { defaultValue: "Model families it serves" })}</summary>
      {failed ? (
        <p className="muted-text" role="alert">{t("tensorfold.families.failed", { defaultValue: "The family list could not be read." })}</p>
      ) : families === null ? (
        <p className="muted-text">{t("tensorfold.families.reading", { defaultValue: "Reading the list…" })}</p>
      ) : families.length === 0 ? (
        <p className="muted-text">{t("tensorfold.families.none", { defaultValue: "The installed TensorFold reports no families." })}</p>
      ) : (
        <ul className="tensorfold-families__list">
          {families.map((family) => (
            <li key={`${family.modelType}-${family.title}`} data-state={familyState(family)}>
              <strong>{family.title}</strong> <span className="muted-text">{word(family)}</span>
              {family.note && !family.offered ? <small className="tensorfold-families__note">{family.note}</small> : null}
            </li>
          ))}
        </ul>
      )}
    </details>
  );
}
