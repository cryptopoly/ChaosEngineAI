/** Songs a chat can hand to the Studio tools, as the upload route accepts them. */
export const CHAT_SONG_EXTENSIONS = [".mp3", ".wav", ".flac", ".m4a", ".ogg"];

export function isChatSong(name: string): boolean {
  return CHAT_SONG_EXTENSIONS.some((ext) => name.toLowerCase().endsWith(ext));
}

/** The line added to the message: the model passes the handle to storyboard_song. */
export function songReference(name: string, handle: string): string {
  return `[Attached song "${name.replace(/["\]\r\n]/g, "")}": ${handle}]`;
}
