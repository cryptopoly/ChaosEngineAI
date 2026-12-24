import { afterEach, describe, expect, it } from "vitest";
import { emptyWorkspace } from "../../defaults";
import type { ChatMessage } from "../../types";
import { answer, api, closeChatPage, openChatPage, question, replies, thread } from "./chatPage";

// CHAT-01: what a message shows of its pictures, and which of them a Retry sends.
afterEach(closeChatPage);

const SHOWN = "data:image/png;base64,aGk=";
const images = (messages: ChatMessage[] | undefined) => messages?.map((message) => message.images);

describe("the pictures of a message", () => {
  it("are in it at once, and by their saved names when the reply is there", async () => {
    const page = await openChatPage();
    await page.act((chat) => chat.setPendingImages(["aGk="]));
    await page.send("What is this?");
    expect(replies[0].asked.images).toEqual(["aGk="]);
    expect(images(page.messages())).toEqual([undefined, undefined, [SHOWN], undefined]);
    const { messageId } = replies[0].asked;
    const saved: ChatMessage = { id: messageId as string, role: "user", text: "What is this?", metrics: null, images: ["picture-1.png"] };
    await page.brings((say) => say.onDone({
      session: thread("c1", { messages: [question, answer, saved, { id: `${messageId}-reply`, role: "assistant", text: "A cat." }] }),
      runtime: emptyWorkspace.runtime,
    } as never));
    expect(images(page.messages())?.[2]).toEqual(["picture-1.png"]);
  });

  it("stay in the message when a Retry sends it again: the backend has them by their names", async () => {
    const asked = { ...question, images: ["picture-1.png"] };
    const page = await openChatPage({ chats: [thread("c1", { messages: [asked, answer] })] });
    await page.act((chat) => chat.handleRetryMessage(1));
    expect(replies[0].asked.images).toBeUndefined();
    expect(images(page.messages())).toEqual([["picture-1.png"], undefined]);
  });

  it("are sent once more with one that never reached the backend", async () => {
    api.checkBackend.mockResolvedValue(false);
    api.getTauriBackendInfo.mockResolvedValue({ managedByTauri: false } as never);
    const page = await openChatPage({ online: false });
    await page.act((chat) => chat.setPendingImages(["aGk="]));
    await page.send("What is this?");
    expect(images(page.messages())).toEqual([undefined, undefined, [SHOWN], undefined]);
    api.checkBackend.mockResolvedValue(true);
    await page.act((chat) => chat.handleRetryMessage(3));
    expect(replies[0].asked.images).toEqual(["aGk="]);
    expect(images(page.messages())?.[2]).toEqual([SHOWN]);
  });

  it("are kept in the chat of this window that a message without a backend begins", async () => {
    api.checkBackend.mockResolvedValue(false);
    api.getTauriBackendInfo.mockResolvedValue({ managedByTauri: false } as never);
    const page = await openChatPage({ online: false, chats: [] });
    await page.act((chat) => chat.setPendingImages(["aGk="]));
    await page.send("What is this?");
    expect(images(page.workspace.chatSessions[0].messages)).toEqual([[SHOWN], undefined]);
  });

  it("go back by their saved names when a message that was just stopped is deleted and Undo brings it back", async () => {
    const page = await openChatPage();
    await page.act((chat) => chat.setPendingImages(["aGk="]));
    await page.send("What is this?");
    const id = replies[0].asked.messageId as string;
    await page.brings((say) => say.onCancelled());
    await page.brings(() => replies[0].close());
    expect(images(page.messages())?.[2]).toEqual([SHOWN]);
    const saved: ChatMessage = { id, role: "user", text: "What is this?", metrics: null, images: ["picture-1.png"] };
    api.getChat.mockResolvedValue(thread("c1", { messages: [question, answer, saved] }));
    api.updateSession.mockResolvedValueOnce(thread("c1")).mockResolvedValueOnce(thread("c1", { messages: [question, answer, saved] }));
    let undo: (() => void) | null = null;
    await page.act(async (chat) => { undo = await chat.handleDeleteMessage(2); });
    expect(api.updateSession).toHaveBeenLastCalledWith("c1", { deleteMessage: id });
    await page.act(() => undo?.());
    expect(api.updateSession).toHaveBeenLastCalledWith("c1", { restoreMessage: { message: saved, before: ["q1", "q1-reply"] } });
    expect(images(page.messages())?.[2]).toEqual(["picture-1.png"]);
  });

  it("one that the backend cannot use goes back to the composer, and the notice says why", async () => {
    const page = await openChatPage();
    await page.act((chat) => chat.setPendingImages(["aGk="]));
    await page.send("What is this?");
    await page.brings((say) => say.onError(JSON.stringify({ code: "badPicture", message: "no" }), { kind: "refused" }));
    expect(page.chat.pendingImages).toEqual(["aGk="]);
    expect(page.error).toMatch(/^The message was not sent, because an attached picture cannot be used\./);
  });
});
