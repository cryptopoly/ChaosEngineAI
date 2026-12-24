/**
 * What the chat's paperclip and a file drop take (SC-4): pictures when the model can see them, documents always.
 * The backend (`DOC_ALLOWED_EXTENSIONS`) and the desktop shell (`dropped_files.rs`) hold the same types; the test
 * compares the three.
 */
import type { TFunction } from "i18next";
import { CHAT_IMAGE_TYPES } from "../../utils/chatImageTypes";

export const CHAT_DOCUMENT_EXTENSIONS = [
  "pdf", "txt", "md", "rst", "csv", "json", "yaml", "yml", "toml", "py", "js", "ts", "tsx", "jsx", "rs", "go",
  "java", "c", "cpp", "h", "hpp", "rb", "php", "swift", "kt", "html", "css", "sh",
];

/** A dropped path has no type of its own, so its ending says which picture it is. */
export const PICTURE_TYPE_BY_EXTENSION: Record<string, string> = {
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  gif: "image/gif",
  webp: "image/webp",
  bmp: "image/bmp",
};

const MAX_PICTURE_MB = 10;
const MAX_DOCUMENT_MB = 50;

export type RefusalReason = "noVision" | "unsupported" | "tooLarge" | "unreadable" | "damaged";

export interface RefusedFile {
  name: string;
  /** ``noText``: the backend read a document and found no text in it. */
  reason: RefusalReason | "noText";
}

export function fileExtension(name: string): string {
  return name.includes(".") ? (name.split(".").pop() ?? "").toLowerCase() : "";
}

/** The file dialog's filter. */
export function attachAccept(picturesAllowed: boolean): string {
  return [...(picturesAllowed ? CHAT_IMAGE_TYPES : []), ...CHAT_DOCUMENT_EXTENSIONS.map((ext) => `.${ext}`)].join(",");
}

/** Why the chat cannot take this file, or null when it can. */
export function refusalFor(file: { name: string; type: string; size: number }, picturesAllowed: boolean): RefusalReason | null {
  if (file.type.startsWith("image/")) {
    if (!CHAT_IMAGE_TYPES.includes(file.type)) return "unsupported";
    if (!picturesAllowed) return "noVision";
    return file.size > MAX_PICTURE_MB * 1024 * 1024 ? "tooLarge" : null;
  }
  if (!CHAT_DOCUMENT_EXTENSIONS.includes(fileExtension(file.name))) return "unsupported";
  return file.size > MAX_DOCUMENT_MB * 1024 * 1024 ? "tooLarge" : null;
}

export function sortAttachments(files: File[], picturesAllowed: boolean): { usable: File[]; refused: RefusedFile[] } {
  const usable: File[] = [];
  const refused: RefusedFile[] = [];
  for (const file of files) {
    const reason = refusalFor(file, picturesAllowed);
    if (reason) refused.push({ name: file.name, reason });
    else usable.push(file);
  }
  return { usable, refused };
}

/** The files of a paste (CHAT-19). Copied cells or a part of a page bring a picture of themselves beside their text:
 * then the text is what was meant. A copied file brings its name as text, but no formatted text. */
export function pastedFiles(clipboard: Pick<DataTransfer, "files" | "types" | "getData">): File[] {
  const textMeant = clipboard.types.includes("text/html") && clipboard.getData("text/plain").trim() !== "";
  return textMeant ? [] : Array.from(clipboard.files);
}

/** Whether a PNG or a JPEG has its end. By what is in it: a picture's name often says another type. */
async function hasEnd(picture: File): Promise<boolean> {
  const bytes = new Uint8Array(await picture.arrayBuffer());
  const text = new TextDecoder("latin1").decode(bytes); // one character for each byte
  if (text.startsWith("PNG", 1)) return text.includes("IEND");
  if (!text.startsWith("\u00ff\u00d8")) return true;
  let at = 2; // over the parts of the header, one of which may hold a small picture with an end of its own
  while (bytes[at] === 0xff && bytes[at + 1] !== 0xda) {
    at += bytes[at + 1] === 0xff ? 1 : 2 + bytes[at + 2] * 256 + bytes[at + 3];
  }
  return text.includes("\u00ff\u00d9", at);
}

/** The pictures the page itself cannot open: the model could not see them either (CHAT-25). The macOS window opens a
 * PNG or a JPEG that was cut short, so its end is looked for. */
export async function damagedPictures(files: File[]): Promise<File[]> {
  if (typeof createImageBitmap !== "function") return [];
  const opened = await Promise.all(files.map(async (file) => {
    if (!file.type.startsWith("image/")) return true;
    try {
      (await createImageBitmap(file)).close();
      return await hasEnd(file);
    } catch {
      return false;
    }
  }));
  return files.filter((_file, index) => !opened[index]);
}

/** One sentence for each refused file, each naming its file. */
export function refusalText(refused: RefusedFile[], t: TFunction<"chat">): string {
  return refused
    .map(({ name, reason }) => {
      switch (reason) {
        case "noText":
          return t("chatContent.noText", {
            defaultValue: "{name} was not attached: it has no text the model could read. It is empty, or a scan (pictures of its pages).",
            name,
          });
        case "noVision":
          return t("attachments.noVision", {
            defaultValue: "{name} is a picture, and this model cannot see pictures. Attach a document, or load a model with vision.",
            name,
          });
        case "tooLarge":
          return t("attachments.tooLarge", {
            defaultValue: "{name} is too large: a picture can be up to {picture} MB and a document up to {document} MB.",
            name, picture: MAX_PICTURE_MB, document: MAX_DOCUMENT_MB,
          });
        case "unreadable":
          return t("attachments.unreadable", { defaultValue: "{name} could not be read. Drop it again, or use the paperclip.", name });
        case "damaged":
          return t("composerRefusal.damaged", {
            defaultValue: "{name} cannot be opened as a picture. The file is damaged or is not a picture.",
            name,
          });
        default:
          return t("composerRefusal.unsupported", {
            defaultValue: "{name} is not a file this chat can read. It takes PDF, text files (TXT, MD, CSV, JSON, HTML), program code and, with a vision model, pictures ({pictures}). Save other documents as PDF first.",
            name, pictures: Object.keys(PICTURE_TYPE_BY_EXTENSION).join(", ").toUpperCase(),
          });
      }
    })
    .join(" ");
}

/** `File` objects as the `FileList` the drop handler takes. */
export function toFileList(files: File[]): FileList {
  const transfer = new DataTransfer();
  files.forEach((file) => transfer.items.add(file));
  return transfer.files;
}
