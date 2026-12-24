import i18next from "i18next";
import { afterEach, describe, expect, it } from "vitest";

import { errorText } from "../errorText";
import {
  formatBytes,
  formatGb,
  formatImageAccessError,
  formatImageLicenseLabel,
  formatImageTimestamp,
  formatReleaseLabel,
  gbFigure,
  imageRuntimeErrorStatus,
  isGatedImageAccessError,
  localizeUpdatedLabel,
  number,
  releaseDateText,
  signedDelta,
  sizeLabel,
} from "../format";

describe("number()", () => {
  it("formats zero", () => {
    expect(number(0)).toBe("0.0");
  });

  it("formats a fractional value with default digits", () => {
    expect(number(1.5)).toBe("1.5");
  });

  it("formats a large integer with default digits", () => {
    expect(number(100)).toBe("100.0");
  });

  it("rounds to the requested number of digits", () => {
    expect(number(3.14159, 2)).toBe("3.14");
  });

  it("pads with trailing zeros when needed", () => {
    expect(number(7, 3)).toBe("7.000");
  });
});

describe("sizeLabel()", () => {
  it("returns a formatted GB label for positive values", () => {
    expect(sizeLabel(4.2)).toBe("4.2 GB");
  });

  it("returns 'Unknown' for zero", () => {
    expect(sizeLabel(0)).toBe("Unknown");
  });

  it("returns 'Unknown' for negative values", () => {
    expect(sizeLabel(-1)).toBe("Unknown");
  });
});

describe("formatBytes(), formatGb() and gbFigure() (FE-9)", () => {
  afterEach(async () => void (await i18next.changeLanguage("en")));

  it("counts files in thousands, with one decimal below 100", () => {
    expect(formatBytes(35e9)).toBe("35 GB");
    expect(formatBytes(4.26e6)).toBe("4.3 MB");
    expect(formatBytes(244e6)).toBe("244 MB");
    expect(formatBytes(2048)).toBe("2 kB");
    expect(formatBytes(12)).toBe("12 B");
    expect(formatBytes(0)).toBe("0 B");
  });

  it("shows a dash for a size nobody knows", () => {
    expect(formatBytes(null)).toBe("—");
    expect(formatBytes(undefined)).toBe("—");
  });

  it("gives memory one decimal, none from 10 GB up", () => {
    expect(formatGb(4)).toBe("4.0 GB");
    expect(formatGb(12.4)).toBe("12 GB");
    expect(gbFigure(8.81)).toBe("8.8");
    expect(gbFigure(60.2)).toBe("60");
  });

  it("follows the app's language without being told it", async () => {
    await i18next.changeLanguage("fr");
    expect(formatBytes(4.26e9).replace(/\s/, " ")).toBe("4,3 Go");
    expect(formatGb(4.26).replace(/\s/, " ")).toBe("4,3 Go");
    expect(gbFigure(4.26)).toBe("4,3");
  });
});

describe("errorText()", () => {
  it("reads the message of an error, and anything else as text", () => {
    expect(errorText(new Error("No room"))).toBe("No room");
    expect(errorText("plain")).toBe("plain");
  });
});

describe("signedDelta()", () => {
  it("prefixes positive values with +", () => {
    expect(signedDelta(2.5)).toBe("+2.5");
  });

  it("does not prefix negative values", () => {
    expect(signedDelta(-1.3)).toBe("-1.3");
  });

  it("does not prefix zero", () => {
    expect(signedDelta(0)).toBe("0.0");
  });

  it("appends a suffix when provided", () => {
    expect(signedDelta(5, 0, "%")).toBe("+5%");
  });
});

describe("formatImageTimestamp()", () => {
  it("formats a valid ISO date string", () => {
    const result = formatImageTimestamp("2024-06-15T14:30:00Z");
    // The exact output depends on locale, but it should not be the raw string
    expect(result).not.toBe("2024-06-15T14:30:00Z");
    expect(result.length).toBeGreaterThan(0);
  });

  it("returns the original string for an invalid date", () => {
    expect(formatImageTimestamp("not-a-date")).toBe("not-a-date");
  });
});

describe("formatImageLicenseLabel()", () => {
  it("returns null for falsy input", () => {
    expect(formatImageLicenseLabel(null)).toBeNull();
    expect(formatImageLicenseLabel(undefined)).toBeNull();
    expect(formatImageLicenseLabel("")).toBeNull();
  });

  it("capitalizes words and replaces hyphens/underscores with spaces", () => {
    expect(formatImageLicenseLabel("apache-2.0")).toBe("Apache 2.0");
    expect(formatImageLicenseLabel("mit_license")).toBe("Mit License");
    expect(formatImageLicenseLabel("mit")).toBe("MIT");
  });
});

describe("isGatedImageAccessError()", () => {
  it("returns false for null/undefined", () => {
    expect(isGatedImageAccessError(null)).toBe(false);
    expect(isGatedImageAccessError(undefined)).toBe(false);
  });

  it("detects gated repo messages", () => {
    expect(isGatedImageAccessError("Cannot access gated repo")).toBe(true);
    expect(isGatedImageAccessError("gated repo requires auth")).toBe(true);
    expect(isGatedImageAccessError("not on the authorized list")).toBe(true);
    expect(isGatedImageAccessError("Access to model is restricted")).toBe(true);
    expect(isGatedImageAccessError("maker/m is gated on Hugging Face. Accept its licence on the model page.")).toBe(true);
  });

  it("returns false for unrelated errors", () => {
    expect(isGatedImageAccessError("network timeout")).toBe(false);
  });
});

describe("formatImageAccessError()", () => {
  it("returns empty string for falsy message", () => {
    expect(formatImageAccessError(null)).toBe("");
    expect(formatImageAccessError(undefined)).toBe("");
  });

  it("returns original message for non-gated errors", () => {
    expect(formatImageAccessError("some other error")).toBe("some other error");
  });

  it("returns gated-access guidance for gated errors", () => {
    const result = formatImageAccessError("Cannot access gated repo", {
      name: "SDXL",
      link: "https://hf.co/sdxl",
    });
    expect(result).toContain("SDXL");
    expect(result).toContain("gated on Hugging Face");
  });
});

describe("imageRuntimeErrorStatus()", () => {
  it("extracts message from Error instances", () => {
    const status = imageRuntimeErrorStatus(new Error("boom"));
    expect(status.activeEngine).toBe("unavailable");
    expect(status.realGenerationAvailable).toBe(false);
    expect(status.message).toBe("boom");
  });

  it("uses a fallback message for non-Error values", () => {
    const status = imageRuntimeErrorStatus("string error");
    expect(status.message).toBe("Image runtime unavailable.");
  });
});

describe("formatReleaseLabel()", () => {
  it("prefers an already-formatted backend label", () => {
    expect(formatReleaseLabel("Released Aug 2024", "2024-08-01")).toBe("Released Aug 2024");
  });

  it("parses a YYYY-MM curated shorthand", () => {
    expect(formatReleaseLabel(null, "2024-08")).toBe("Released Aug 2024");
  });

  it("parses a YYYY-MM-DD curated shorthand", () => {
    expect(formatReleaseLabel(null, "2025-02-15")).toBe("Released Feb 2025");
  });

  it("parses a full ISO datetime from the Hugging Face API", () => {
    expect(formatReleaseLabel(null, "2024-11-12T09:30:00.000Z")).toBe("Released Nov 2024");
  });

  it("returns null when both inputs are empty or invalid", () => {
    expect(formatReleaseLabel(null, null)).toBeNull();
    expect(formatReleaseLabel(null, "not-a-date")).toBeNull();
    expect(formatReleaseLabel("", "")).toBeNull();
  });
});

describe("release and updated labels in the app's language (B0252)", () => {
  afterEach(async () => {
    await i18next.changeLanguage("en");
  });

  it("reads the backend's English label as a date", () => {
    expect(releaseDateText("Released Nov 2026")).toBe("Nov 2026");
    expect(releaseDateText("Released 2025")).toBe("2025");
    expect(releaseDateText("sd.cpp · territory-limited")).toBeNull();
  });

  it("formats the month in another language instead of leaving English", async () => {
    await i18next.changeLanguage("de");
    // The month is written the German way ("Nov. 2026"); the word Released comes from the de bundle, which the
    // tests do not load.
    expect(formatReleaseLabel("Released Nov 2026")).toContain("Nov. 2026");
    expect(releaseDateText(null, "2026-03")).toBe("März 2026");
  });

  it("localizes the catalogue's updated labels and keeps the rest", () => {
    expect(localizeUpdatedLabel("Updated 3 weeks ago")).toBe("Updated 3 weeks ago");
    expect(localizeUpdatedLabel("Released Oct 2025")).toBe("Released Oct 2025");
    expect(localizeUpdatedLabel("Diffusers · NVIDIA")).toBe("Diffusers · NVIDIA");
  });
});
