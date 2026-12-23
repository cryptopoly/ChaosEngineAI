/** Python's names for what went wrong, wherever a sentence starts: "RuntimeError: ", "torch.OutOfMemoryError: ". */
const EXCEPTION_NAMES = /(^|[:(]\s*)(?:(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception):\s+)+/g;

/** Why a run failed, as the backend says it, without the names of Python's exceptions (M17). */
export function plainRunFailure(message: string): string {
  return message.replace(EXCEPTION_NAMES, "$1").trim() || message;
}
