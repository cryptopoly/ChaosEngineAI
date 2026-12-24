import i18next, { type TFunction } from "i18next";
import { afterEach, describe, expect, it } from "vitest";
import de from "../../../locales/de/dashboard.json";
import { activityTimeLabel } from "../DashboardTab";

const t = ((_key: string, options?: { defaultValue?: string }) => options?.defaultValue ?? _key) as unknown as TFunction;
const NOW = 1_800_000_000_000;
const item = (secondsAgo?: number) => ({ time: "Now", title: "x", detail: "y", at: secondsAgo === undefined ? undefined : NOW / 1000 - secondsAgo });

describe("activity times (SHELL-17)", () => {
  it("says Now for the last minute and for an older backend without a time", () => {
    expect(activityTimeLabel(item(10), t, "en", NOW)).toBe("Now");
    expect(activityTimeLabel(item(), t, "en", NOW)).toBe("Now");
  });

  it("says how long ago after that, in the app's language", () => {
    expect(activityTimeLabel(item(120), t, "en", NOW)).toBe("2 min. ago");
    expect(activityTimeLabel(item(3 * 3600), t, "en", NOW)).toBe("3 hr. ago");
    expect(activityTimeLabel(item(86400), t, "en", NOW)).toBe("yesterday");
  });
});

describe("the text beside an activity title of the backend", () => {
  afterEach(async () => {
    i18next.removeResourceBundle("de", "dashboard");
    await i18next.changeLanguage("en");
  });

  it("has the plural and the figures of the app's language", async () => {
    i18next.addResourceBundle("de", "dashboard", de);
    await i18next.changeLanguage("de");
    expect(i18next.t("dashboard:activityText.modelLoaded")).toBe("Modell geladen");
    expect(i18next.t("dashboard:activityText.filesCopied", { n: 1, gb: 1.5 })).toBe("1 Datei, 1,5 GB");
    expect(i18next.t("dashboard:activityText.settingsFound", { n: 12, folders: 1 })).toBe("12 Modelle in 1 konfigurierten Verzeichnis gefunden.");
  });
});
