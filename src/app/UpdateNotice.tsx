import { useSyncExternalStore } from "react";
import { useTranslation } from "react-i18next";
import {
  checkForUpdates, dismissUpdate, downloadUpdate, installUpdate, skipUpdate, updateState, type UpdateState,
} from "../updater";

/** Where an update stands, with what can be done about it: a line above every page that never takes the focus. */
export function UpdateNotice() {
  const update = useSyncExternalStore(updateState.subscribe, updateState.get, updateState.get);
  if (!update || (update.step === "ready" && update.later)) return null;
  return (
    <div className="workspace-status-stack">
      <UpdateLine update={update} />
    </div>
  );
}

export function UpdateLine({ update }: { update: UpdateState }) {
  const { t } = useTranslation("common");
  const failed = update.step === "failed";
  return (
    <div className={`notice-banner update-notice${failed ? " error-banner" : ""}`} data-step={update.step}>
      <div className="update-notice__text">
        <span role={failed ? "alert" : "status"}>{sentence(update, t)}</span>
        {update.step === "downloading" && update.percent !== null ? (
          <span className="update-notice__percent">{t("updateNotice.percent", { defaultValue: "{percent}%", percent: update.percent })}</span>
        ) : null}
        {update.step === "offered" && update.notes.length > 0 ? (
          <ul className="update-notice__notes">
            {update.notes.map((note, index) => <li key={index}>{note}</li>)}
          </ul>
        ) : null}
        {failed ? (
          <details>
            <summary>{t("updateNotice.details", { defaultValue: "Details" })}</summary>
            <span className="mono-text">{update.raw}</span>
          </details>
        ) : null}
      </div>
      <Buttons update={update} />
    </div>
  );
}

type Translate = ReturnType<typeof useTranslation<"common">>["t"];

function sentence(update: UpdateState, t: Translate): string {
  const { version } = update;
  switch (update.step) {
    case "offered":
      return t("updateNotice.offered", {
        defaultValue: "Version {version} is available. You have {current}. You can go on working while it downloads. The app restarts afterwards to install it.",
        version,
        current: update.current,
      });
    case "downloading":
      return t("updateNotice.downloading", { defaultValue: "Downloading version {version}", version });
    case "ready":
      return t("updateNotice.ready", { defaultValue: "Version {version} is downloaded. The app restarts to install it.", version });
    case "installing":
      return t("updateNotice.installing", { defaultValue: "Installing version {version}. The app restarts by itself.", version });
    case "installed":
      return t("updateNotice.installed", { defaultValue: "Version {version} is installed. If the app does not restart by itself, close it and open it again.", version });
    case "failed":
      if (update.offline) {
        return t("updateNotice.offline", { defaultValue: "No connection to the update server. Check your internet connection, then try again." });
      }
      return {
        check: t("updateNotice.checkFailed", { defaultValue: "The app could not check for updates." }),
        download: t("updateNotice.downloadFailed", {
          defaultValue: "Version {version} could not be downloaded. You can go on working with version {current}.",
          version,
          current: update.current,
        }),
        install: t("updateNotice.installFailed", {
          defaultValue: "Version {version} could not be installed. You can go on working with version {current}.",
          version,
          current: update.current,
        }),
      }[update.at];
  }
}

function Buttons({ update }: { update: UpdateState }) {
  const { t } = useTranslation("common");
  if (update.step === "offered") {
    return (
      <Choices
        no={[[t("updateNotice.skip", { defaultValue: "Skip this version" }), skipUpdate], [t("updateNotice.later", { defaultValue: "Later" }), dismissUpdate]]}
        yes={[t("actions.download", { defaultValue: "Download" }), downloadUpdate]}
      />
    );
  }
  if (update.step === "ready") {
    return (
      <Choices
        no={[[t("updateNotice.later", { defaultValue: "Later" }), dismissUpdate]]}
        yes={[t("updateNotice.restartNow", { defaultValue: "Restart now" }), installUpdate]}
      />
    );
  }
  if (update.step === "failed") {
    return (
      <Choices
        no={[[t("actions.dismiss", { defaultValue: "Dismiss" }), dismissUpdate]]}
        yes={[t("actions.tryAgain", { defaultValue: "Try again" }), { check: checkForUpdates, download: downloadUpdate, install: installUpdate }[update.at]]}
      />
    );
  }
  return null;
}

type Choice = [label: string, act: () => void | Promise<void>];

function Choices({ no, yes }: { no: Choice[]; yes: Choice }) {
  return (
    <div className="update-notice__actions">
      {no.map(([label, act]) => (
        <button key={label} className="secondary-button" type="button" onClick={() => void act()}>{label}</button>
      ))}
      <button className="primary-button" type="button" onClick={() => void yes[1]()}>{yes[0]}</button>
    </div>
  );
}
