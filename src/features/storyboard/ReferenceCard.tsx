/**
 * One character, place or style on the Cast tab: up to four pictures (each removable), the name, "What it looks
 * like", how many shots use it, and Remove. A picture is added through the picker, or by dropping or pasting
 * an image on the card. Fields save when they lose focus. An empty card (no name, words or picture) says that no
 * shot uses it until it is filled in.
 */
import { useEffect, useRef, useState, type ClipboardEvent, type DragEvent } from "react";
import { useTranslation } from "react-i18next";
import { PlusIcon, TrashIcon, CloseIcon } from "../../components/icons/ActionIcons";
import type { StoryboardRefImage, StoryboardReference } from "../../types";
import { isEmptyReference } from "./castLock";
import { MediaViewer } from "./MediaViewer";
import { PaletteSwatches } from "./PaletteSwatches";
import { MAX_PICTURES, isSmallPicture, picturesFrom } from "./pickerLogic";
import { useProjectFileUrl } from "./ProjectMedia";
import type { SaveResult } from "./unsavedText";
import { useUnsavedText } from "./useUnsavedText";

export interface ReferenceCardProps {
  projectId: string;
  reference: StoryboardReference;
  usedBy: number;
  disabled: boolean;
  /** Focus the name field on arrival (a card just added). */
  autoFocus?: boolean;
  /** Saves the name and / or description; a promise of whether it landed keeps refused text (S-O). */
  onEdit: (patch: { name?: string; description?: string }) => SaveResult;
  onRemove: () => void;
  onRemovePicture: (index: number) => void;
  onOpenPicker: () => void;
  onFiles: (files: File[]) => void;
  /** A style (S15): the colours read from its pictures; with `onRemoveColour` each can be taken out. */
  palette?: string[];
  onRemoveColour?: (index: number) => void;
  /** The "What it looks like" placeholder (a style asks for the look instead). */
  descriptionPlaceholder?: string;
  /** A character: the "In every shot" switch is shown when `onInEveryShot` is given. */
  inEveryShot?: boolean;
  onInEveryShot?: (on: boolean) => void;
}

function Picture({ projectId, image, index, name, disabled, onRemove, onOpen }: {
  projectId: string;
  image: StoryboardRefImage;
  index: number;
  name: string;
  disabled: boolean;
  onRemove: () => void;
  onOpen: () => void;
}) {
  const { t } = useTranslation("studio");
  const url = useProjectFileUrl(projectId, image.path, image.hash, { thumb: 512 });
  const [small, setSmall] = useState(false);
  return (
    <figure className="cast-card__picture">
      {url ? (
        <button
          type="button"
          className="cast-card__picture-open"
          title={t("viewer.open", { defaultValue: "Open large" })}
          aria-label={t("viewer.openPicture", { defaultValue: "Open picture {n} large", n: index + 1 })}
          onClick={onOpen}
        >
          <img
            src={url}
            alt={t("cast.pictureAlt", { defaultValue: "{name}, picture {n}", name: name || t("cast.unnamed", { defaultValue: "Unnamed" }), n: index + 1 })}
            onLoad={(event) => setSmall(isSmallPicture(event.currentTarget.naturalWidth, event.currentTarget.naturalHeight))}
          />
        </button>
      ) : (
        <span className="cast-card__picture-empty" aria-hidden="true" />
      )}
      <button
        type="button"
        className="cast-card__picture-remove"
        disabled={disabled}
        aria-label={t("cast.removePicture", { defaultValue: "Remove picture {n}", n: index + 1 })}
        title={t("cast.removePicture", { defaultValue: "Remove picture {n}", n: index + 1 })}
        onClick={onRemove}
      >
        <CloseIcon aria-hidden="true" />
      </button>
      {small ? <figcaption className="cast-card__small">{t("cast.small", { defaultValue: "Small picture; results may drift." })}</figcaption> : null}
    </figure>
  );
}

export function ReferenceCard({
  projectId, reference, usedBy, disabled, autoFocus, onEdit, onRemove, onRemovePicture, onOpenPicker, onFiles,
  palette, onRemoveColour, descriptionPlaceholder, inEveryShot, onInEveryShot,
}: ReferenceCardProps) {
  const { t } = useTranslation("studio");
  const [name, setName] = useState(reference.name);
  const [description, setDescription] = useState(reference.description);
  const [over, setOver] = useState(false);
  // The picture shown large (B1465); null while the viewer is closed.
  const [viewing, setViewing] = useState<number | null>(null);
  useEffect(() => setName(reference.name), [reference.name]);
  useEffect(() => setDescription(reference.description), [reference.description]);
  const room = MAX_PICTURES - reference.images.length;
  // What was typed and not saved yet. The fields stay editable while an edit is on its way (the edits queue up),
  // and anything typed is saved before the picker opens, so nothing typed is lost.
  const saved = useRef({ name: reference.name, description: reference.description });
  useEffect(() => {
    saved.current = { name: reference.name, description: reference.description };
  }, [reference.name, reference.description]);
  const nameField = useRef<HTMLInputElement>(null);
  // A card just added takes the focus on its name, so typing goes straight in.
  useEffect(() => {
    if (autoFocus) nameField.current?.focus();
  }, [autoFocus]);
  const unsavedName = useUnsavedText(`ref:${reference.id}:name`, {
    text: name,
    dirty: name !== saved.current.name,
    send: (text) => onEdit({ name: text }),
    restore: setName,
  });
  const unsavedDescription = useUnsavedText(`ref:${reference.id}:description`, {
    text: description,
    dirty: description !== saved.current.description,
    send: (text) => onEdit({ description: text }),
    restore: setDescription,
  });
  function flush() {
    const patch: { name?: string; description?: string } = {};
    if (name !== saved.current.name) patch.name = name;
    if (description !== saved.current.description) patch.description = description;
    if (Object.keys(patch).length === 0) return;
    saved.current = { name, description };
    const result = onEdit(patch);
    if (patch.name !== undefined) unsavedName.track(name, result);
    if (patch.description !== undefined) unsavedDescription.track(description, result);
  }

  function onDrop(event: DragEvent) {
    event.preventDefault();
    event.stopPropagation();
    setOver(false);
    const files = picturesFrom(event.dataTransfer?.files, room);
    if (files.length > 0) onFiles(files);
  }

  function onPaste(event: ClipboardEvent) {
    const target = event.target as HTMLElement;
    if (target.matches("input, textarea")) return; // pasting text into a field stays text
    const files = picturesFrom(event.clipboardData?.files, room);
    if (files.length === 0) return;
    event.preventDefault();
    onFiles(files);
  }

  const label = name || t("cast.unnamed", { defaultValue: "Unnamed" });
  return (
    <article
      className={`cast-card${over ? " cast-card--over" : ""}`}
      aria-label={label}
      data-ref-id={reference.id}
      onDragOver={(event) => {
        if (room <= 0) return;
        event.preventDefault();
        event.stopPropagation();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={onDrop}
      onPaste={onPaste}
    >
      <div className="cast-card__pictures">
        {reference.images.map((image, index) => (
          <Picture
            key={`${image.path}-${index}`}
            projectId={projectId}
            image={image}
            index={index}
            name={name}
            disabled={disabled}
            onRemove={() => onRemovePicture(index)}
            onOpen={() => setViewing(index)}
          />
        ))}
        {room > 0 ? (
          <button
            type="button"
            className="cast-card__add-picture"
            aria-label={t("cast.addPictureFor", { defaultValue: "Add a picture of {name}", name: label })}
            onMouseDown={flush} // stays enabled while the save lands, or the click after it would be lost
            onClick={() => {
              flush();
              onOpenPicker();
            }}
          >
            <PlusIcon aria-hidden="true" />
            <span>{t("cast.addPicture", { defaultValue: "Add picture" })}</span>
            <span className="muted-text">{t("cast.room", { defaultValue: "{n} of {max}", n: reference.images.length, max: MAX_PICTURES })}</span>
          </button>
        ) : null}
      </div>
      <div className="cast-card__fields">
        <input
          type="text"
          className="text-input"
          value={name}
          maxLength={200}
          ref={nameField}
          placeholder={t("board.references.name", { defaultValue: "Name" })}
          aria-label={t("board.references.name", { defaultValue: "Name" })}
          onChange={(event) => setName(event.target.value)}
          onBlur={flush}
          onKeyDown={(event) => {
            if (event.key === "Enter") flush();
          }}
        />
        {unsavedName.notice}
        <textarea
          className="text-area"
          rows={2}
          value={description}
          maxLength={4000}
          placeholder={descriptionPlaceholder ?? t("board.references.description", { defaultValue: "What it looks like" })}
          aria-label={descriptionPlaceholder ?? t("board.references.description", { defaultValue: "What it looks like" })}
          onChange={(event) => setDescription(event.target.value)}
          onBlur={flush}
        />
        {unsavedDescription.notice}
        {palette !== undefined ? (
          palette.length > 0 ? (
            <div className="cast-card__palette">
              <span className="muted-text">{t("board.style.paletteLabel", { defaultValue: "Colours read from the pictures" })}</span>
              <PaletteSwatches colours={palette} label={t("board.style.paletteLabel", { defaultValue: "Colours read from the pictures" })} disabled={disabled} onRemove={onRemoveColour} />
            </div>
          ) : (
            <p className="muted-text cast-card__used">{t("board.style.noPalette", { defaultValue: "Add a picture to read its colours." })}</p>
          )
        ) : (
          <p className="muted-text cast-card__used">
            {t("cast.usedBy", { defaultValue: "{n, plural, =0 {Not used by a shot yet} one {Used by # shot} other {Used by # shots}}", n: usedBy })}
          </p>
        )}
        {isEmptyReference(reference) ? (
          <p className="muted-text cast-card__empty" role="note">
            {t("cast.emptyNote", { defaultValue: "Empty: give it a name, a few words or a picture, or remove it. Until then no shot uses it." })}
          </p>
        ) : null}
        {onInEveryShot ? (
          <div className="cast-card__every">
            <label className="check-row">
              <input
                type="checkbox"
                role="switch"
                checked={Boolean(inEveryShot)}
                disabled={disabled}
                onChange={(event) => onInEveryShot(event.target.checked)}
              />
              {t("cast.inEveryShot", { defaultValue: "In every shot" })}
            </label>
            <p className="muted-text">
              {t("cast.inEveryShotHint", { defaultValue: "Puts this character in every shot, now and later. A shot can still leave them out in its editor." })}
            </p>
          </div>
        ) : null}
      </div>
      <button
        type="button"
        className="secondary-button icon-button cast-card__remove"
        disabled={disabled}
        aria-label={t("cast.remove", { defaultValue: "Remove {name}", name: label })}
        title={t("cast.remove", { defaultValue: "Remove {name}", name: label })}
        onClick={onRemove}
      >
        <TrashIcon />
      </button>
      {viewing !== null ? (
        <MediaViewer
          projectId={projectId}
          items={reference.images.map((image, index) => ({
            rel: image.path,
            version: image.hash,
            kind: "still" as const,
            label: t("cast.pictureAlt", { defaultValue: "{name}, picture {n}", name: label, n: index + 1 }),
          }))}
          start={viewing}
          onClose={() => setViewing(null)}
        />
      ) : null}
    </article>
  );
}
