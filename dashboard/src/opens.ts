import type { KeyboardEvent } from "react";

/** Click, Enter or Space opens the clip. */
export const opens = (clip: string, onClip: (clip: string) => void) => ({
  onClick: () => onClip(clip),
  onKeyDown: (e: KeyboardEvent) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    e.preventDefault();
    onClip(clip);
  },
});
