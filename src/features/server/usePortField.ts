import { useState } from "react";

export const PORT_MIN = 1024;
export const PORT_MAX = 65535;

function portOf(text: string): number | null {
  const port = text.trim() === "" ? NaN : Number(text);
  return Number.isInteger(port) && port >= PORT_MIN && port <= PORT_MAX ? port : null;
}

/**
 * The port as it is typed (AA-25): a field bound to the number turned an empty one into 0 and what was typed next into
 * "09945". `onPort` gets only a port the server can use; anything else stays in the field with `usable` false.
 */
export function usePortField(port: number, onPort: (port: number) => void) {
  // Null: nothing typed, so the field follows the setting.
  const [typed, setTyped] = useState<string | null>(null);
  const text = typed ?? String(port);
  return {
    text,
    usable: portOf(text) !== null,
    type(next: string) {
      setTyped(next);
      const value = portOf(next);
      if (value !== null) onPort(value);
    },
    leave() {
      if (portOf(text) !== null) setTyped(null);
    },
  };
}
