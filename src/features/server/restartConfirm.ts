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

let asking = false;

/**
 * Whether to go on with a restart of the backend (Server, and Settings > Storage and Diagnostics). Asks when a reply, a job, a
 * download or an install is running, with what would be lost, and when that cannot be read; otherwise answers yes at once.
 * A second press while it checks or asks answers no: the first one decides.
 */
export async function confirmRestart(): Promise<boolean> {
  if (asking) return false;
  asking = true;
  try {
    return await askToRestart();
  } finally {
    asking = false;
  }
}

async function askToRestart(): Promise<boolean> {
  const options = {
    title: i18next.t("common:serverTab.restartConfirm.title", { defaultValue: "Restart the server?" }),
    confirmLabel: i18next.t("common:serverTab.restart", { defaultValue: "Restart" }),
  };
  const work = await getRunningWork().catch(() => null);
  const lines = work ? runningWorkLines(work) : [];
  const allChecked = work !== null && work.unchecked.length === 0;
  if (lines.length === 0) {
    if (allChecked) return true;
    return appConfirmAction(
      i18next.t("common:serverTab.restartConfirm.unknown", {
        defaultValue: "The app could not check everything that may be running. A restart ends any reply, render, download or install that is not finished.",
      }),
      "stop",
      options,
    );
  }
  if (!allChecked) {
    lines.push(i18next.t("common:serverTab.restartConfirm.unchecked", { defaultValue: "More may be running: the app could not check everything" }));
  }
  return appConfirmAction(
    i18next.t("common:serverTab.restartConfirm.body", {
      defaultValue: "A restart ends this work:\n{list}\n\nWhat is not finished is lost or has to be started again. Finished pictures, clips and files stay.",
      list: lines.map((line) => `• ${line}`).join("\n"),
    }),
    "stop",
    options,
  );
}
