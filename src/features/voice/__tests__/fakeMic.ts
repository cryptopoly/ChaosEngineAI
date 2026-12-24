import { vi } from "vitest";

/** A microphone for tests: it opens when `answer` says so, and hears what `say` gives it. */
export function fakeMic() {
  const asked: Array<{ resolve: (stream: MediaStream) => void; reject: (error: unknown) => void }> = [];
  const processors: Array<{ onaudioprocess: ((event: unknown) => void) | null }> = [];
  const mic = {
    /** How often the page asked for the microphone. */
    asked: 0,
    /** Microphones that are open now. */
    open: 0,
    /** The oldest request that has no answer yet gets its microphone. */
    async answer() {
      mic.open += 1;
      let live = true;
      const track = {
        stop: () => {
          if (live) mic.open -= 1;
          live = false;
        },
      };
      asked.shift()?.resolve({ getTracks: () => [track] } as unknown as MediaStream);
      await settled();
    },
    async refuse(error: unknown) {
      asked.shift()?.reject(error);
      await settled();
    },
    say(seconds: number) {
      const processor = processors[processors.length - 1];
      processor?.onaudioprocess?.({ inputBuffer: { getChannelData: () => new Float32Array(seconds * 16_000).fill(0.2) } });
    },
  };
  const node = () => ({ connect: () => {}, disconnect: () => {}, gain: { value: 1 } });
  vi.stubGlobal("navigator", {
    mediaDevices: {
      getUserMedia: () => {
        mic.asked += 1;
        return new Promise((resolve, reject) => asked.push({ resolve, reject }));
      },
    },
  });
  vi.stubGlobal(
    "AudioContext",
    class {
      sampleRate = 16_000;
      createMediaStreamSource = node;
      createGain = node;
      createScriptProcessor = () => {
        const processor = { ...node(), onaudioprocess: null };
        processors.push(processor);
        return processor;
      };
      close = async () => {};
    },
  );
  return mic;
}

/** Lets every answer that is ready arrive. Works with a stopped clock too. */
export async function settled(): Promise<void> {
  for (let i = 0; i < 20; i += 1) await Promise.resolve();
}
