/** The pictures of a message, small; a click shows one large. */
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { CloseIcon } from "../../components/icons/ActionIcons";
import { OutputImage } from "../../components/OutputImage";
import { useDialogFocus } from "../../hooks/useDialogFocus";
import { isOwnPicture, pictureAddress } from "./sentPictures";
import "./messagePictures.css";

export function MessagePictures({ chatId, images }: { chatId: string; images: string[] }) {
  const { t } = useTranslation("chat");
  // The reply brings the names of pictures that this window sent itself. They are the same ones, so nothing blinks.
  const [first] = useState(images);
  const [large, setLarge] = useState<number | null>(null);
  const sources = images.map((image, n) => pictureAddress(chatId, isOwnPicture(first[n]) ? first[n] : image));
  const name = (n: number) => t("chatContent.picture", { defaultValue: "Picture {n}", n: n + 1 });
  return (
    <div className="message-pictures">
      <div className="message-pictures__row">
        {sources.map((src, n) => (
          <button key={n} type="button" className="message-pictures__one" onClick={() => setLarge(n)}
            aria-label={t("chatContent.pictureLarge", { defaultValue: "Show picture {n} large", n: n + 1 })}>
            <OutputImage src={src} alt={name(n)} />
          </button>
        ))}
      </div>
      <small className="message-meta">
        {t("chatContent.pictureOnce", {
          count: images.length,
          defaultValue: "{count, plural, one {The model sees this picture with this message only. Attach it again to ask more about it.} other {The model sees these pictures with this message only. Attach them again to ask more about them.}}",
        })}
      </small>
      {large !== null && sources[large] ? (
        <LargePicture src={sources[large]} name={name(large)} onClose={() => setLarge(null)} />
      ) : null}
    </div>
  );
}

function LargePicture({ src, name, onClose }: { src: string; name: string; onClose: () => void }) {
  const { t } = useTranslation("common");
  const dialog = useRef<HTMLDivElement>(null);
  useDialogFocus(dialog, { onEscape: onClose });
  const close = t("actions.close", { defaultValue: "Close" });
  return (
    <div className="modal-overlay" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <div ref={dialog} className="modal-content message-picture-large" role="dialog" aria-modal="true" aria-label={name}>
        <button type="button" className="secondary-button icon-button" aria-label={close} title={close} onClick={onClose}>
          <CloseIcon />
        </button>
        <OutputImage src={src} alt={name} large />
      </div>
    </div>
  );
}
