import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import type { SdcppJob, SdcppStatus } from "../../api/sdcpp";
import { SDCPP_JOB, SDCPP_STATUS } from "../../components/models/__tests__/fixtures";
import type { UseSdcppInstallReturn } from "../../hooks/useSdcppInstall";

const hook: { value: Partial<UseSdcppInstallReturn> } = { value: {} };
vi.mock("../../hooks/useSdcppInstall", async (original) => ({
  ...(await original<typeof import("../../hooks/useSdcppInstall")>()),
  useSdcppInstall: () => ({ status: null, requestError: null, busy: false, install: vi.fn(), cancel: vi.fn(), remove: vi.fn(), ...hook.value }),
}));

import { SdcppPanel } from "./SdcppPanel";

function render(status: Partial<SdcppStatus> | null, job: Partial<SdcppJob> = {}, rest: Partial<UseSdcppInstallReturn> = {}): string {
  hook.value = { ...rest, status: status && { ...SDCPP_STATUS, ...status, job: { ...SDCPP_JOB, ...job } } };
  return renderToStaticMarkup(<SdcppPanel backendOnline />);
}
const buttons = (html: string) => [...html.matchAll(/<button[^>]*>([^<]*)<\/button>/g)].map((match) => match[1]);

describe("SdcppPanel", () => {
  it("shows nothing before the state is known", () => {
    expect(render(null)).toBe("");
  });

  it("offers the install with its size where nothing is installed", () => {
    const html = render({});
    expect(html).toContain("Not installed.");
    expect(html).toContain("Downloads 48.8 MB and needs 244 MB of free disk space.");
    expect(buttons(html)).toEqual(["Install (48.8 MB)"]);
  });

  it("says that Remove deletes a whole build when the record of it is damaged", () => {
    const html = render({ removable: true, unusedBuild: true });
    expect(html).toContain("A downloaded build is on the disk");
    expect(buttons(html)).toEqual(["Install (48.8 MB)", "Remove the downloaded build"]);
    // An install that was cut short is no such build.
    expect(render({ removable: true })).not.toContain("A downloaded build is on the disk");
  });

  it("shows how far the download is, with Cancel and no second Install", () => {
    const html = render({ removable: true }, { phase: "downloading", running: true, bytesDone: 12_000_000, bytesTotal: 48_000_000 });
    expect(html).toContain("Downloading: 12 MB of 48 MB");
    expect(html).toMatch(/<progress[^>]*value="0.25"/);
    expect(buttons(html)).toEqual(["Cancel"]);
    expect(render({}, { phase: "checking", running: true })).toContain("Checking that it runs on this computer");
    expect(render({}, { phase: "downloading", running: true, cancelling: true })).toMatch(/aria-disabled="true"[^>]*>Cancel/);
    // Not ``disabled``: the browser takes the keyboard focus away from a button that is.
    expect(render({}, {}, { busy: true })).toMatch(/<button[^>]*aria-disabled="true"[^>]*>Install/);
    expect(render({}, {}, { busy: true })).not.toContain('disabled=""');
  });

  it("says plainly what went wrong, with the detail, and offers it again", () => {
    const html = render({}, { phase: "error", errorCode: "network", error: "Could not download x (timed out)" });
    expect(html).toContain("Check your internet connection");
    expect(html).toContain("Could not download x (timed out)");
    expect(buttons(html)).toEqual(["Try again (48.8 MB)"]);
    expect(render({}, {}, { requestError: "The backend is busy" })).toContain("The backend is busy");
  });

  it("says that a cancelled download carries on, and can delete it", () => {
    const html = render({ removable: true }, { phase: "cancelled" });
    expect(html).toContain("carries on where the download stopped");
    expect(buttons(html)).toEqual(["Install (48.8 MB)", "Delete the unfinished download"]);
  });

  it("gives the reason and the script instead of a button where there is no build", () => {
    const html = render({ canInstall: false, reasonCode: "macTooOld", downloadBytes: null });
    expect(html).toContain("needs macOS 26 or newer");
    expect(html).toContain("scripts/build-sdcpp.sh builds it");
    expect(buttons(html)).toEqual([]);
  });

  it("offers Remove, and Update only for an older build", () => {
    const installed = { source: "installed" as const, installed: true, removable: true, installedBuild: 1278 };
    expect(render(installed)).toContain("Installed: build 1278.");
    expect(buttons(render(installed))).toEqual(["Remove the downloaded build"]);
    const older = render({ ...installed, installedBuild: 1200, updateAvailable: true });
    expect(older).toContain("Installed: build 1200.");
    expect(buttons(older)).toEqual(["Update (48.8 MB)", "Remove the downloaded build"]);
  });

  it("leaves a person's own build alone unless it is too old for some models", () => {
    const own = { source: "own" as const, path: "/home/me/.chaosengine/bin/sd" };
    expect(render(own)).toContain("your own build in /home/me/.chaosengine/bin/sd");
    expect(buttons(render(own))).toEqual([]);
    const old = render({ ...own, ownBuildOutdated: 1204 });
    expect(old).toContain("your own build 1204");
    expect(buttons(old)).toEqual(["Install (48.8 MB)"]);
  });

  it("offers no Update of the installed build while a person's own build is the one in use", () => {
    const both = { source: "own" as const, path: "/home/me/.chaosengine/bin/sd", installed: true, removable: true, installedBuild: 1200, updateAvailable: true };
    expect(buttons(render(both))).toEqual(["Remove the downloaded build"]);
    expect(buttons(render({ ...both, source: "bundled" }))).toEqual(["Remove the downloaded build"]);
    expect(buttons(render({ ...both, ownBuildOutdated: 1204 }))).toEqual(["Update (48.8 MB)", "Remove the downloaded build"]);
  });

  it("says that an own build does not start, and offers the install", () => {
    const broken = { brokenOwnBuild: "/home/me/.chaosengine/bin/sd" };
    const html = render(broken);
    expect(html).toContain("Your own build in /home/me/.chaosengine/bin/sd does not start on this computer");
    expect(buttons(html)).toEqual(["Install (48.8 MB)"]);
    expect(render({ ...broken, source: "installed", installed: true, installedBuild: 1278 })).toContain("does not start on this computer");
    expect(render({})).not.toContain("does not start");
  });
});
