import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { MessagePictures } from "../MessagePictures";
import { ownPicture, pictureAddress, picturesToSendAgain } from "../sentPictures";

describe("the pictures of a message (CHAT-01)", () => {
  const shown = (seen: boolean) => renderToStaticMarkup(
    <MessagePictures chatId="c1" images={[ownPicture("aGk="), "picture-1.png"]} seen={seen} />);

  it("each has a button that shows it large", () => {
    const html = shown(true);
    expect(html.match(/<button/g)).toHaveLength(2);
    expect(html).toContain('src="data:image/png;base64,aGk="');
    expect(html).toContain('aria-label="Show picture 2 large"');
    expect(html).not.toContain("no longer sees");
  });

  it("one line says that later questions do not see them", () => {
    expect(shown(false).match(/The model no longer sees these pictures\./g)).toHaveLength(1);
  });

  it("a saved one has its address in the chat, whatever the names are", () => {
    expect(pictureAddress("c 1", "a/../b.png")).toBe("/api/chat/sessions/c%201/images/a%2F..%2Fb.png");
    expect(picturesToSendAgain(["picture-1.png", ownPicture("aGk=")])).toEqual(["aGk="]);
    expect(picturesToSendAgain(undefined)).toEqual([]);
  });
});
