/**
 * "Use in storyboard" on a library card (D0180). The card shows two actions and a menu, so the storyboard
 * menu is one item of that menu: picking it shows the project list under the card's actions, already open.
 * One card at a time has it; the notice of a failed send stays with that card.
 */
import { useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { ActionMenuItem } from "../ActionMenu";
import { SendToStoryboardMenu } from "../SendToStoryboardMenu";
import { hasSingleTarget, sendMenuVisible, type SendItem } from "../../features/storyboard/sendToStoryboardLogic";
import type { useSendToStoryboard } from "../../features/storyboard/useSendToStoryboard";

type Storyboard = ReturnType<typeof useSendToStoryboard>;

export interface GallerySend {
  /** The menu item for one card; nothing when the storyboard is off or the item has no file. */
  menuItem: (cardId: string, item: SendItem | null) => ActionMenuItem[];
  /** The storyboard menu for the card it was asked on; nothing for every other card. */
  footer: (cardId: string, item: SendItem | null) => ReactNode;
}

export function useGallerySend(storyboard: Storyboard): GallerySend {
  const { t } = useTranslation("studio");
  const [openFor, setOpenFor] = useState<string | null>(null);
  return {
    menuItem(cardId, item) {
      if (!item || !sendMenuVisible(storyboard.enabled, item)) return [];
      const label = hasSingleTarget(item)
        ? t("sendToStoryboard.send", { defaultValue: "Send to storyboard" })
        : t("sendToStoryboard.use", { defaultValue: "Use in storyboard" });
      return [
        {
          id: "storyboard",
          label,
          onSelect: () => {
            void storyboard.loadProjects();
            setOpenFor(cardId);
          },
        },
      ];
    },
    footer(cardId, item) {
      if (openFor !== cardId || !item) return null;
      return (
        <SendToStoryboardMenu
          key={cardId}
          item={item}
          projects={storyboard.projects}
          loaded={storyboard.loaded}
          busy={storyboard.busy}
          notice={storyboard.notice}
          enabled={storyboard.enabled}
          initialOpen
          onOpen={() => void storyboard.loadProjects()}
          onDismissNotice={storyboard.dismissNotice}
          onSend={(projectId, target) => storyboard.send(item, projectId, target)}
        />
      );
    },
  };
}
