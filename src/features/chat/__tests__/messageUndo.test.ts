import { describe, expect, it } from "vitest";
import type { ChatMessage } from "../../../types";
import { putMessageBack } from "../messageUndo";

const say = (id: string): ChatMessage => ({ id, role: "user", text: id });
const [a, b, c, d] = ["a", "b", "c", "d"].map(say);
const ids = (messages: ChatMessage[]) => messages.map((m) => m.id).join("");

describe("Undo of a deleted message in the window (SC-18)", () => {
  it("puts it at its place, also with new messages after it", () => {
    expect(ids(putMessageBack([b, c], a, []))).toBe("abc");
    expect(ids(putMessageBack([a, c], b, [a]))).toBe("abc");
    expect(ids(putMessageBack([a, b, d], c, [a, b]))).toBe("abcd");
  });

  it("goes by the nearest one before it that is still there", () => {
    expect(ids(putMessageBack([a, d], c, [a, b]))).toBe("acd");
    expect(ids(putMessageBack([d], c, [a, b]))).toBe("cd");
  });

  it("does nothing when it is there already", () => {
    const shown = [a, { ...b }];
    expect(putMessageBack(shown, b, [a])).toBe(shown);
  });

  it("knows a message without an id by the object", () => {
    const [first, second] = [{ role: "user", text: "Hi" }, { role: "assistant", text: "Hello" }] as ChatMessage[];
    expect(putMessageBack([first], second, [first])).toEqual([first, second]);
    expect(putMessageBack([first, second], second, [first])).toHaveLength(2);
  });
});
