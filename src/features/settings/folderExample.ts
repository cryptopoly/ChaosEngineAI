/** An example folder as people write one on this computer (SC-20). ``platform`` is the backend's: Windows, Darwin or
 *  Linux. ``otherDrive``: for a folder that is meant to go on another drive than the home folder's. */
export function folderExample(platform: string | undefined, name: string, otherDrive = false): string {
  if (platform === "Windows") return `D:\\${name}`;
  if (otherDrive && platform === "Darwin") return `/Volumes/AI/${name}`;
  if (otherDrive && platform === "Linux") return `/mnt/ai/${name}`;
  return `~/${name}`;
}
