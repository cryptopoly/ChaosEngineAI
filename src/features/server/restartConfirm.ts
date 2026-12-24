import i18next from "i18next";
import { getRunningWork, type RunningWork } from "../../api/models";
import { appConfirmAction } from "../../utils/appConfirm";

/** One line for each thing a restart would end. */
export function runningWorkLines(work: RunningWork): string[] {
  const lines = work.jobs.map((job) => {
    const step = job.totalSteps > 0
      ? i18next.t("common:serverTab.engineBusy.step", { defaultValue: "step {step} of {total}", step: Math.min(job.step, job.totalSteps), total: job.totalSteps })
      : "";
    return i18next.t("common:serverTab.restartConfirm.job", {
      defaultValue: "{kind, select, image {Image} video {Video} music {Music or sound} voice {Voice} upscale {Upscale} benchmark {Benchmark} conversion {Conversion} filmExport {Film export} shots {Studio Projects, shots} castPictures {Studio Projects, cast pictures} spokenLines {Studio Projects, spoken lines} ambience {Studio Projects, ambience} load {Loading model} keepGoing {Keep going} other {Job}}: {detail}",
      kind: job.kind,
      detail: [job.label, step].filter(Boolean).join(", "),
    }).replace(/\s*[:：]\s*$/, ""); // no label and no steps
  });
  if (work.waiting > 0) {
    lines.push(i18next.t("common:serverTab.restartConfirm.waiting", { defaultValue: "{count, plural, one {# job} other {# jobs}} waiting to start", count: work.waiting }));
  }
  if (work.replies > 0) {
    lines.push(i18next.t("common:serverTab.restartConfirm.replies", { defaultValue: "{count, plural, one {# chat or API reply} other {# chat or API replies}}", count: work.replies }));
  }
  for (const name of work.downloads) {
    lines.push(i18next.t("common:serverTab.restartConfirm.download", { defaultValue: "Download: {name}", name }));
  }
  for (const name of work.installs) {
    lines.push(i18next.t("common:serverTab.restartConfirm.install", {
      // A space opens each arm: "{{" would be read as a value to fill in.
      defaultValue: "Install:{name, select, gpuRuntime { GPU runtime} embeddingModel { document search model} lipSyncScore { lip sync score} videoUpscale { video upscale} voice { voice} music { music} musicCopy { copy of the music weights} sounds { sounds} modelMove { model folder being moved} pythonPackage { Python package} other { {other}}}",
      name,
      other: name,
    }));
  }
  return lines;
}

/** What to ask before the running work ends, or null when nothing is running for sure. `more`: other lines of the list. */
function question(work: RunningWork | null, more: string[], body: (list: string) => string, unknown: string): string | null {
  const lines = [...(work ? runningWorkLines(work) : []), ...more];
  const allChecked = work !== null && work.unchecked.length === 0;
  if (lines.length === 0) return allChecked ? null : unknown;
  if (!allChecked) {
    lines.push(i18next.t("common:serverTab.restartConfirm.unchecked", { defaultValue: "More may be running: the app could not check everything" }));
  }
  return body(lines.map((line) => `• ${line}`).join("\n"));
}

let asking = false;

/**
 * Whether to go on with a restart of the backend (Server, and Settings > Storage and Diagnostics), or of the whole app to
 * install the version `update`. Asks when a reply, a job, a download or an install is running, with what would be lost,
 * and when that cannot be read; otherwise answers yes at once.
 * A second press while it checks or asks answers no: the first one decides.
 */
export async function confirmRestart(update?: string): Promise<boolean> {
  if (asking) return false;
  asking = true;
  try {
    return await askToRestart(update);
  } finally {
    asking = false;
  }
}

async function askToRestart(update?: string): Promise<boolean> {
  const typed = update !== undefined && [...document.querySelectorAll("textarea")].some((field) => !field.readOnly && field.value.trim());
  const message = question(
    await getRunningWork().catch(() => null),
    typed ? [i18next.t("common:updateNotice.typedText", { defaultValue: "Text on the open page: check that it is sent or saved" })] : [],
    (list) => i18next.t("common:serverTab.restartConfirm.body", {
      defaultValue: "A restart ends this work:\n{list}\n\nWhat is not finished is lost or has to be started again. Finished pictures, clips and files stay.",
      list,
    }),
    i18next.t("common:serverTab.restartConfirm.unknown", {
      defaultValue: "The app could not check everything that may be running. A restart ends any reply, render, download or install that is not finished.",
    }),
  );
  if (message === null) return true;
  return appConfirmAction(message, "stop", update === undefined
    ? {
      title: i18next.t("common:serverTab.restartConfirm.title", { defaultValue: "Restart the server?" }),
      confirmLabel: i18next.t("common:serverTab.restart", { defaultValue: "Restart" }),
    }
    : {
      title: i18next.t("common:updateNotice.restartTitle", { defaultValue: "Restart to install version {version}?", version: update }),
      confirmLabel: i18next.t("common:updateNotice.restartNow", { defaultValue: "Restart now" }),
      cancelLabel: i18next.t("common:updateNotice.later", { defaultValue: "Later" }),
    });
}

/** The shell closes the window by itself when the page says nothing for two seconds (closing.rs). */
const LIST_WITHIN_MS = 1500;

/**
 * Whether the app may close (D0319): the same question as before a restart, and yes at once when nothing is running.
 * `onAsk` is called just before the question shows; `more`: work the backend does not know of.
 */
export async function confirmClose(onAsk: () => void, more: string[] = []): Promise<boolean> {
  const late = new Promise<null>((resolve) => setTimeout(() => resolve(null), LIST_WITHIN_MS));
  const message = question(
    await Promise.race([getRunningWork().catch(() => null), late]),
    more,
    (list) => i18next.t("common:closeApp.body", {
      defaultValue: "Closing the app ends this work:\n{list}\n\nWhat is not finished is lost or has to be started again. Finished pictures, clips and files stay.",
      list,
    }),
    i18next.t("common:closeApp.unknown", {
      defaultValue: "The app could not check everything that may be running. Closing it ends any reply, render, download or install that is not finished.",
    }),
  );
  if (message === null) return true;
  onAsk();
  return appConfirmAction(message, "stop", {
    title: i18next.t("common:closeApp.title", { defaultValue: "Close the app?" }),
    confirmLabel: i18next.t("common:closeApp.confirm", { defaultValue: "Close" }),
    first: true,
  });
}
