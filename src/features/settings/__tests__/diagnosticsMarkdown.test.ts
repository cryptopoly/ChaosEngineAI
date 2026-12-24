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

  it("knows the folder in an address, from inside WSL and with the accent written the other way", () => {
    const home = "C:\\Users\\Zo\u00e9 (work) Lee";
    expect(withoutHome("file:///C:/Users/Zo%C3%A9%20(work)%20Lee/x | /mnt/c/Users/Zo\u00e9 (work) Lee/x | /mnt/d/Users/x", [home]))
      .toBe("file:///~/x | ~/x | /mnt/d/Users/x");
    for (const [one, other] of [["Zo\u00e9", "Zoe\u0301"], ["Zoe\u0301", "Zo\u00e9"]]) {
      expect(withoutHome(`/Users/${one}/x /Users/${other}/x file:///Users/${encodeURI(other)}/x`, [`/Users/${one}`])).toBe("~/x ~/x file:~/x");
    }
    expect(withoutHome("/Users/Zoe\u0301/x", ["/Users/Zoe"])).toBe("/Users/Zoe\u0301/x"); // another account
  });

  it("does nothing without a home folder, or when that is the root", () => {
    expect(withoutHome("/usr/bin", [])).toBe("/usr/bin");
    expect(withoutHome("/usr/bin", ["/"])).toBe("/usr/bin");
  });
});
