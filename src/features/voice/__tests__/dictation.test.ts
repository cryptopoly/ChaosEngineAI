import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const transcribeBlob = vi.hoisted(() => vi.fn());
vi.mock("../../../api/voice", async (original) => ({ ...(await original<object>()), transcribeBlob }));

import { renderHook, stubPage } from "../../../hooks/__tests__/renderHook";
import { dismissDictation, retryDictation, transcribeDictation, useDictation } from "../dictation";
import type { Recording } from "../recorder";

const recording = (startedIn: Recording["startedIn"] = "alpha", end: Recording["end"] = "stop"): Recording => ({
  blob: new Blob(["sound"]), seconds: 2, end, startedIn,
});
const heard = (text: string) => ({ text });
let asks: Set<unknown>;

/** A Chat page: the chat it shows, what its message box holds and what it sent. */
async function chatPage(open: string | null = "alpha") {
  const chat = { box: "", sent: [] as string[] };
  const shows: { chatId: string | null | undefined } = { chatId: open };
  const page = await renderHook(() =>
    useDictation({
      chatId: shows.chatId,
      onTranscript: (text) => {
        chat.box = [chat.box, text].filter(Boolean).join(" ");
      },
      onAutoSend: () => chat.sent.push(chat.box),
    }),
  );
  return {
    chat,
    page,
    show: (chatId: string | null | undefined) => {
      shows.chatId = chatId;
      return page.again();
    },
  };
}

beforeEach(() => {
  stubPage();
  asks = new Set();
  Object.assign(window, {
    addEventListener: (_: string, ask: unknown) => asks.add(ask),
    removeEventListener: (_: string, ask: unknown) => asks.delete(ask),
  });
  transcribeBlob.mockReset();
});
afterEach(() => {
  dismissDictation();
  vi.unstubAllGlobals();
});

describe("dictation into Chat (SND-08)", () => {
  it("keeps the recording when its text did not come, and tries again with the same audio", async () => {
    const { chat, page } = await chatPage();
    const mine = recording();
    transcribeBlob.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    await transcribeDictation(mine, { model: "a" });
    await page.again();
    expect(page.now.phase).toBe("failed");
    expect(page.now.error?.sentence).toBe("The backend is not answering. Try again when the app has reconnected.");
    expect(page.now.error?.details).toBe("Failed to fetch");
    expect(asks.size).toBe(1);
    transcribeBlob.mockResolvedValueOnce(heard("hello there"));
    await retryDictation({ model: "b" });
    await page.again();
    expect(transcribeBlob).toHaveBeenLastCalledWith(mine.blob, "dictation.wav", { model: "b" });
    expect(page.now).toEqual({ phase: "idle", error: null, heardNothing: false });
    expect(chat).toEqual({ box: "hello there", sent: ["hello there"] });
    expect(asks.size).toBe(0);
    await page.close();
  });

  it("keeps an earlier recording when another one is made, and brings both texts in order", async () => {
    const { chat, page } = await chatPage();
    transcribeBlob.mockRejectedValueOnce(new Error("no"));
    await transcribeDictation(recording(), {});
    transcribeBlob.mockResolvedValueOnce(heard("one")).mockResolvedValueOnce(heard("two"));
    await transcribeDictation(recording(), {});
    expect(chat.box).toBe("one two");
    await page.close();
  });

  it("holds the text of a recording that ended by leaving Chat until Chat is open again, and does not send it", async () => {
    const first = await chatPage();
    await first.page.close();
    transcribeBlob.mockResolvedValueOnce(heard("still here"));
    await transcribeDictation(recording("alpha", "left"), {});
    expect(asks.size).toBe(1);
    const second = await chatPage();
    expect(second.chat).toEqual({ box: "still here", sent: [] });
    expect(asks.size).toBe(0);
    await second.page.close();
  });

  it("does not send the text into another visit of the page", async () => {
    const first = await chatPage();
    let answer = (_: { text: string }) => {};
    transcribeBlob.mockReturnValueOnce(new Promise((resolve) => (answer = resolve)));
    const running = transcribeDictation(recording(), {});
    await first.page.close();
    const second = await chatPage();
    expect(second.page.now.phase).toBe("transcribing");
    answer(heard("late"));
    await running;
    expect(second.chat).toEqual({ box: "late", sent: [] });
    await second.page.close();
  });

  it("sends nothing by itself into another chat that was opened on the same page meanwhile", async () => {
    const { chat, page, show } = await chatPage("alpha");
    let answer = (_: { text: string }) => {};
    transcribeBlob.mockReturnValueOnce(new Promise((resolve) => (answer = resolve)));
    const running = transcribeDictation(recording(), {});
    await show("beta");
    answer(heard("for alpha"));
    await running;
    expect(chat).toEqual({ box: "for alpha", sent: [] });
    await page.close();
  });

  it("sends nothing by itself when the recording was begun in another chat, or with none open", async () => {
    const { chat, page, show } = await chatPage("beta");
    transcribeBlob.mockResolvedValue(heard("words"));
    await transcribeDictation(recording(), {});
    await transcribeDictation(recording(null), {});
    expect(chat).toEqual({ box: "words words", sent: [] });
    // With no chat open the message starts one, and it goes by itself as long as none was opened.
    await show(null);
    await transcribeDictation(recording(null), {});
    expect(chat.sent).toEqual(["words words words"]);
    await page.close();
  });

  it("sends nothing by itself with Try again in another chat, and does in its own", async () => {
    const { chat, page, show } = await chatPage("alpha");
    transcribeBlob.mockRejectedValueOnce(new Error("no")).mockResolvedValue(heard("one"));
    await transcribeDictation(recording(), {});
    await show("beta");
    await retryDictation({});
    expect(chat).toEqual({ box: "one", sent: [] });

    await show("alpha");
    transcribeBlob.mockRejectedValueOnce(new Error("no")).mockResolvedValue(heard("two"));
    await transcribeDictation(recording(), {});
    await show("beta");
    await show("alpha");
    await retryDictation({});
    expect(chat).toEqual({ box: "one two", sent: ["one two"] });
    await page.close();
  });

  it("sends nothing by itself while the page does not say which chat it shows", async () => {
    const { chat, page, show } = await chatPage();
    await show(undefined);
    transcribeBlob.mockResolvedValueOnce(heard("words"));
    await transcribeDictation({ ...recording(), startedIn: undefined }, {});
    expect(chat).toEqual({ box: "words", sent: [] });
    await page.close();
  });

  it("does not send a recording that something else ended, a call for example", async () => {
    const { chat, page } = await chatPage();
    transcribeBlob.mockResolvedValueOnce(heard("half a thought"));
    await transcribeDictation(recording("alpha", "left"), {});
    expect(chat).toEqual({ box: "half a thought", sent: [] });
    await page.close();
  });

  it("says when nothing was heard", async () => {
    const { chat, page } = await chatPage();
    transcribeBlob.mockResolvedValueOnce(heard("  "));
    await transcribeDictation(recording(), {});
    await page.again();
    expect(page.now.heardNothing).toBe(true);
    expect(chat).toEqual({ box: "", sent: [] });
    await page.close();
  });
});
