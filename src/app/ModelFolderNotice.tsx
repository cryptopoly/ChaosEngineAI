/** Above every Models page: the chosen model folder cannot be opened, so its models are not shown (MS-04). Without it
 * the pages look as on a new computer, and a person downloads everything again. */
import { useTranslation } from "react-i18next";
import { DataNoticeText } from "../features/settings/dataNotices";
import { requestSettingsSection } from "../features/settings/settingsSection";
import type { AppTabContext } from "./context";
import type { TabView } from "./tabViews";
import "./modelFolderNotice.css";

export function ModelFolderNotice({ ctx }: { ctx: Pick<AppTabContext, "workspace" | "setActiveTab"> }) {
  const { t } = useTranslation("common");
  const folder = ctx.workspace.settings?.modelFolderMissing;
  if (!folder) return null;
  return (
    <div className="callout warning model-folder-notice" role="status" data-testid="model-folder-missing">
      <DataNoticeText notice={{ id: folder, kind: "missingModelFolder", path: folder }} />
      <div className="button-row">
        <button
          className="secondary-button"
          type="button"
          onClick={() => {
            requestSettingsSection("storage");
            ctx.setActiveTab("settings");
          }}
        >
          {t("modelFolder.openStorage", { defaultValue: "Open Storage" })}
        </button>
      </div>
    </div>
  );
}

export function withModelFolderNotice(View: TabView): TabView {
  return function ModelsPage({ ctx }) {
    return (
      <>
        <ModelFolderNotice ctx={ctx} />
        <View ctx={ctx} />
      </>
    );
  };
}
