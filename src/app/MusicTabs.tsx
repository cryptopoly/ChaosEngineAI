import { MusicLibraryTab } from "../features/music/MusicLibraryTab";
import { MusicModelsPage } from "../features/music/MusicModelsPage";
import { MusicStudioTab } from "../features/music/MusicStudioTab";
import type { AppTabContext } from "./context";

/** The app's system folder picker (the one the Settings delivery folders use); null when cancelled or unavailable. */
async function pickFolder(): Promise<string | null> {
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    return (await invoke<string | null>("pick_directory")) || null;
  } catch {
    return null;
  }
}

/** The three Music screens. Only reachable when HOME_STUDIO_ENABLED is true. */
export function MusicModelsView({ ctx }: { ctx: AppTabContext }) {
  const { musicState, backendOnline, modelsAvailability, setAreaAvailability, handleOpenExternalUrl } = ctx;
  return (
    <MusicModelsPage
      music={musicState}
      backendOnline={backendOnline}
      availability={modelsAvailability.music}
      onAvailabilityChange={(value) => setAreaAvailability("music", value)}
      onOpenExternalUrl={(url) => void handleOpenExternalUrl(url)}
    />
  );
}

export function MusicStudioView({ ctx }: { ctx: AppTabContext }) {
  return (
    <MusicStudioTab
      music={ctx.musicState}
      backendOnline={ctx.backendOnline}
      onTabChange={ctx.setActiveTab}
      onOpenExternalUrl={(url) => void ctx.handleOpenExternalUrl(url)}
      onRevealPath={(path) => void ctx.handleRevealPath(path)}
      onPickDirectory={pickFolder}
    />
  );
}

export function MusicLibraryView({ ctx }: { ctx: AppTabContext }) {
  return (
    <MusicLibraryTab
      music={ctx.musicState}
      backendOnline={ctx.backendOnline}
      onTabChange={ctx.setActiveTab}
      onOpenExternalUrl={(url) => void ctx.handleOpenExternalUrl(url)}
      onRevealPath={(path) => void ctx.handleRevealPath(path)}
    />
  );
}
