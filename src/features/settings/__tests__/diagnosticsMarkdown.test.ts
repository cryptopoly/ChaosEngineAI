import { describe, expect, it } from "vitest";
import { withoutHome } from "../diagnosticsMarkdown";

describe("withoutHome (MS-21)", () => {
  it("writes ~ for the home folder wherever it stands, and leaves its neighbours", () => {
    const text = [
      "/home/sam/.chaosengine", "PATH=/usr/bin:/home/sam/bin:/home/sam", "cwd=/home/sam.", "`/home/sam`",
      "/home/sam2/x", "/home/sam-old", "/home/sam.old/x", "/home/samuel",
    ].join("\n");
    expect(withoutHome(text, ["/home/sam"])).toBe([
      "~/.chaosengine", "PATH=/usr/bin:~/bin:~", "cwd=~.", "`~`",
      "/home/sam2/x", "/home/sam-old", "/home/sam.old/x", "/home/samuel",
    ].join("\n"));
  });

  it("knows every spelling of a Windows path", () => {
    const text = String.raw`C:\Users\Sam Lee\AppData | c:\users\sam lee | C:/Users/Sam Lee/x | "C:\\Users\\Sam Lee\\y" | C:\Users\SAMLEE~1\Temp`;
    expect(withoutHome(text, [String.raw`C:\Users\Sam Lee`, String.raw`C:\Users\SAMLEE~1`]))
      .toBe(String.raw`~\AppData | ~ | ~/x | "~\\y" | ~\Temp`);
  });

  it("does nothing without a home folder, or when that is the root", () => {
    expect(withoutHome("/usr/bin", [])).toBe("/usr/bin");
    expect(withoutHome("/usr/bin", ["/"])).toBe("/usr/bin");
  });
});
