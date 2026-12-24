/**
 * The pictures of a message (CHAT-01). The backend keeps their files beside the chat and a message has their names. One
 * that this window has just sent, or that never reached the backend, is a `data:` address until the saved message comes.
 */
const OWN = /^data:[^,]*,/;

export function isOwnPicture(image: string | undefined): image is string {
  return image !== undefined && OWN.test(image);
}

/** A picture as the composer holds it, for its message. A browser looks at the picture itself, not at the type named. */
export function ownPicture(base64: string): string {
  return `data:image/png;base64,${base64}`;
}

/** What goes with a message sent again: the backend has those that it gave a name. */
export function picturesToSendAgain(images: string[] | undefined): string[] {
  return (images ?? []).filter(isOwnPicture).map((image) => image.replace(OWN, ""));
}

/** Where `OutputImage` gets a picture from. */
export function pictureAddress(chatId: string, image: string): string {
  return isOwnPicture(image) ? image : `/api/chat/sessions/${encodeURIComponent(chatId)}/images/${encodeURIComponent(image)}`;
}
