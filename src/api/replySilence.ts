/**
 * When a chat reply counts as dead: judged by silence, never by how long the reply takes (BC-03).
 *
 * The backend sends a sign of life every 10 s while a turn has nothing to say yet: a model that reads a long prompt or
 * is being loaded, a tool or a render at work, a reply that waits behind another one. Those can take as long as they
 * need. A reply already being written is judged by its words alone, so one that stops in the middle is given up. The
 * backend gives up on a silent engine by itself (after 4 minutes in the middle of a reply, 30 before it), so these
 * limits are for a backend that no longer answers.
 */
export const REPLY_SILENCE_MS = 5 * 60_000;
/** Before the backend answers at all: a message that loads its model waits here for the whole load. */
export const FIRST_ANSWER_MS = 30 * 60_000;
/** A whole reply in one answer (Compare in a message, Delve): the backend's own limit, 30 minutes, comes first. */
export const WHOLE_REPLY_MS = 31 * 60_000;

export interface SilenceWatch {
  /** Something of the reply arrived; `writing`: a piece of its text or thinking. */
  heard: (writing: boolean) => void;
  /** The backend says it is still at it. */
  stillWorking: () => void;
  stop: () => void;
}

export function watchForSilence(onSilence: () => void): SilenceWatch {
  let timer = setTimeout(onSilence, FIRST_ANSWER_MS);
  let writing = false;
  const restart = () => {
    clearTimeout(timer);
    timer = setTimeout(onSilence, REPLY_SILENCE_MS);
  };
  return {
    heard: (isWriting) => {
      writing = isWriting;
      restart();
    },
    stillWorking: () => {
      if (!writing) restart();
    },
    stop: () => clearTimeout(timer),
  };
}
