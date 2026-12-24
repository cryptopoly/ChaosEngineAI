import { beforeEach, describe, expect, it, vi } from "vitest";

let text: typeof import("../useTypedText");
beforeEach(async () => {
  vi.resetModules();
  text = await import("../useTypedText");
});

const field = (value: string, tagName = "TEXTAREA") => ({ tagName, value, isConnected: true });
const typeIn = (target: ReturnType<typeof field>) => text.noteTyping(target as unknown as HTMLElement);

describe("text that is typed and not sent (FS-01)", () => {
  it("is none before anything is typed, and none in a search field", () => {
    expect(text.hasTypedText()).toBe(false);
    typeIn(field("qwen", "INPUT"));
    expect(text.hasTypedText()).toBe(false);
  });

  it("goes when it is sent or cleared", () => {
    const composer = field("Hello");
    typeIn(composer);
    expect(text.hasTypedText()).toBe(true);
    composer.value = "";
    expect(text.hasTypedText()).toBe(false);
    composer.isConnected = false;
    expect(text.hasTypedText()).toBe(false);
  });

  it("counts on when its page is left, whatever is typed and sent elsewhere", () => {
    const prompt = field("A harbour at dawn");
    typeIn(prompt);
    prompt.isConnected = false;
    const composer = field("Hello");
    typeIn(composer);
    composer.value = "";
    expect(text.hasTypedText()).toBe(true);
  });
});
