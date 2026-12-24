import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));

import { MessagePictures } from "../MessagePictures";
import { ownPicture, pictureAddress, picturesToSendAgain } from "../sentPictures";

describe("the pictures of a message (CHAT-01)", () => {
  it("each has a button that shows it large, and one line says that later questions do not see them", () => {
    const html = renderToStaticMarkup(<MessagePictures chatId="c1" images={[ownPicture("aGk="), "picture-1.png"]} />);
    expect(html.match(/<button/g)).toHaveLength(2);
    expect(html).toContain('src="data:image/png;base64,aGk="');
    expect(html).toContain('aria-label="Show picture 2 large"');
    expect(html.match(/with this message only/g)).toHaveLength(1);
  });

  it("a saved one has its address in the chat, whatever the names are", () => {
    expect(pictureAddress("c 1", "a/../b.png")).toBe("/api/chat/sessions/c%201/images/a%2F..%2Fb.png");
    expect(picturesToSendAgain(["picture-1.png", ownPicture("aGk=")])).toEqual(["aGk="]);
    expect(picturesToSendAgain(undefined)).toEqual([]);
  });
});
