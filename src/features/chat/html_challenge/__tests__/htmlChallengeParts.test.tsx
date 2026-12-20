import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { readChallengeStream } from "../challengeApi";
import { ChallengeSetupPanel } from "../ChallengeSetupPanel";
import { applySlotStreamEvent } from "../htmlChallengeTabHelpers";
import { emptySlotStates } from "../../htmlChallengeHelpers";

// Parts moved out of HtmlChallengeTab (B1408).
const noop = () => undefined;

describe("readChallengeStream", () => {
  it("hands each data line to onEvent, across chunk breaks, and returns the challenge id", async () => {
    const chunks = ['data: {"model":"a","token":"Hel', 'lo"}\ndata: not json\n', 'data: {"challenge":{"id":"c1"}}\n'];
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(new TextEncoder().encode(chunk));
        controller.close();
      },
    });
    const events: unknown[] = [];
    const id = await readChallengeStream(new Response(body), (event) => events.push(event));
    expect(id).toBe("c1");
    expect(events).toEqual([{ model: "a", token: "Hello" }, { challenge: { id: "c1" } }]);
  });
});

describe("applySlotStreamEvent", () => {
  it("adds tokens to the slot and says Generating once loaded", () => {
    let states = applySlotStreamEvent(emptySlotStates(), { model: "a", loaded: true });
    expect(states.a.loadingMessage).toBe("Generating...");
    states = applySlotStreamEvent(states, { model: "a", token: "<html>" });
    expect(states.a.text).toBe("<html>");
    expect(applySlotStreamEvent(states, {})).toBe(states);
  });
});

describe("ChallengeSetupPanel", () => {
  it("shows the prompt library, the layout toggle and Run Challenge", () => {
    const html = renderToStaticMarkup(
      <ChallengeSetupPanel
        title="" prompt="" busy={false} manifest={null} challenges={[]} selectedChallengeId="" historySearch=""
        historyOpen={false} loadingChallengeId={null} layoutMode="row" slotCount={2} completedChallenge={false}
        completedValidChallenge={false} canRunChallenge={false} onTitleChange={noop} onPromptChange={noop}
        onLayoutModeChange={noop} onHistorySearchChange={noop} onHistoryOpenChange={noop} onLoadChallenge={noop}
        onDeleteChallenge={noop} onNewChallenge={noop} onAddSlot={noop} onCancelChallenge={noop} onRunChallenge={noop}
        onUsePromptInNewChallenge={noop} onRevealPath={noop} onOpenFilePath={noop} onBrowsePrompts={noop}
      />,
    );
    expect(html).toContain("Prompt library");
    expect(html).toContain("Run Challenge");
    expect(html).toContain("Add model");
  });
});
