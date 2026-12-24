import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";

/**
 * Empty-state CTA for the Chat tab on a fresh install (FU-056 follow-up).
 *
 * Renders inside the empty thread when the user opens Chat before
 * downloading their first chat model. Instead of just "Send a message
 * to start the conversation." (which silently auto-loads the largest
 * MLX direct variant — broken on Windows + slow on Macs), this card
 * points the user at the Discover tab where they can pick their own
 * starter.
 *
 * Two states:
 *   - No chat models in the library → the first model for this computer
 *     and a small one for a quick try, and "Browse models"
 *   - Models present but none loaded → "Load a model from Models →" hint
 *
 * Both states are non-blocking — the composer is still usable above,
 * but sending without a model does nothing useful, so the card sits
 * inside the thread where the empty conversation would otherwise be.
 */

export interface ChatEmptyStateBannerProps {
  /** True when the library has zero chat-capable models. Drives the
   * primary CTA (Discover for new users, Models for users who have
   * downloaded but not loaded). */
  noChatModelsInstalled: boolean;
  /** The buttons that get a first model (`app/firstModels.tsx`); null when none can be named. */
  firstModels?: ReactNode;
  /** Fired when the user clicks the primary CTA. The parent maps this
   * to the appropriate tab change. */
  onBrowseDiscover: () => void;
  /** Fired when the user clicks "go to Models" (only shown when they
   * already have at least one chat model). */
  onOpenModels: () => void;
}

export function ChatEmptyStateBanner({
  noChatModelsInstalled,
  firstModels,
  onBrowseDiscover,
  onOpenModels,
}: ChatEmptyStateBannerProps) {
  const { t } = useTranslation("chat");

  if (noChatModelsInstalled) {
    return (
      <div className="chat-empty-banner" role="region" aria-label={t("emptyBanner.getStartedAriaLabel", { defaultValue: "Get started with chat" })}>
        <h3 className="chat-empty-banner-title">
          {t("emptyBanner.welcomeTitle", {
            defaultValue: "Welcome to ChaosEngineAI Chat",
          })}
        </h3>
        <p className="chat-empty-banner-body">
          {firstModels
            ? t("firstModel.body", { defaultValue: "To chat, first download a model: one of these, or another one under Chat > Models." })
            : t("emptyBanner.welcomeBody", {
                defaultValue:
                  "Pick a chat model from Chat > Models to get started. For a first run, choose one of the small models (1 to 2 GB): they download in a minute or two and run on any laptop.",
              })}
        </p>
        {firstModels}
        <div className="chat-empty-banner-actions">
          <button
            type="button"
            className={firstModels ? "secondary-button" : "primary-button"}
            onClick={onBrowseDiscover}
          >
            {t("emptyBanner.browseDiscover", { defaultValue: "Browse models" })}
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="chat-empty-banner" role="region" aria-label={t("emptyBanner.loadModelAriaLabel", { defaultValue: "Load a model to chat" })}>
      <h3 className="chat-empty-banner-title">
        {t("emptyBanner.noModelTitle", { defaultValue: "Choose a model to start chatting" })}
      </h3>
      <p className="chat-empty-banner-body">
        {t("emptyBanner.noModelLoaded", {
          defaultValue:
            "A model needs to be loaded before you can chat. Pick one from your library to bring it into memory.",
        })}
      </p>
      <div className="chat-empty-banner-actions">
        <button type="button" className="primary-button" onClick={onOpenModels}>
          {t("emptyBanner.chooseModel", { defaultValue: "Choose a model" })}
        </button>
      </div>
    </div>
  );
}
