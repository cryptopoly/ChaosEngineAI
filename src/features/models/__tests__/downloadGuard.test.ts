import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { TFunction } from "i18next";
import i18next from "i18next";
import type { Fit } from "../../../components/models";
import { answerConfirm, subscribeConfirm, type ConfirmRequest } from "../../../utils/appConfirm";
import { downloadIfWanted } from "../hub/downloadGuard";

const t = i18next.getFixedT("en", "library") as unknown as TFunction<"library">;
const fit = (status: Fit["status"]): Fit => ({ status, needGb: 41.6, usableGb: 22, headroomPct: -89, reason: "Weights 38 GB", basis: "estimated" });

describe("downloading a size that will not run here (SC-13)", () => {
  let asked: ConfirmRequest | undefined;
  let stop: () => void;
  beforeEach(() => {
    asked = undefined;
    stop = subscribeConfirm((queue) => { asked = queue[0]; });
  });
  afterEach(() => stop());

  it.each([fit("fits"), fit("tight"), null])("starts at once when it may run, or nobody knows", async (verdict) => {
    const download = vi.fn();
    await downloadIfWanted({ name: "GLM Q4", size: "19 GB", fit: verdict }, t, download);
    expect(asked).toBeUndefined();
    expect(download).toHaveBeenCalledOnce();
  });

  it.each([[fit("wont-fit"), true], [fit("unknown"), false]] as const)("asks first, with the reason and the size", async (verdict, answer) => {
    const download = vi.fn();
    const done = downloadIfWanted({ name: "GLM Q4", size: "19 GB", fit: verdict, freeBytes: 12_300_000_000 }, t, download);
    expect(asked?.title).toContain("GLM Q4");
    expect(asked?.message).toContain("Weights 38 GB");
    expect(asked?.message).toContain("The download takes 19 GB of disk space; 12.3 GB is free.");
    expect(download).not.toHaveBeenCalled();
    answerConfirm(asked!.id, answer);
    await done;
    expect(download).toHaveBeenCalledTimes(answer ? 1 : 0);
  });
});
