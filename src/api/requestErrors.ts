/** What a request that failed says when the backend sent no reason of its own, in the person's language. */
import i18next from "i18next";

/** The backend did not answer in time. The name tells it apart: the words are translated. */
export class RequestTimeoutError extends Error {
  name = "RequestTimeoutError";
}

/** The caller stopped the request itself. */
export class RequestCancelledError extends Error {
  name = "RequestCancelledError";
}

/** A request this app gave up on after waiting: told by name, since its words are translated. */
export function isRequestTimeout(error: unknown): boolean {
  return error instanceof Error && error.name === "RequestTimeoutError";
}

export function requestFailedText(status: number): string {
  return i18next.t("errors:request.failed", { defaultValue: "Request failed with status {status}", status: String(status) });
}

export function requestTimeoutText(path: string, timeoutMs: number): string {
  return i18next.t("errors:request.timeout", {
    defaultValue: "Request to {path} timed out after {seconds}s",
    path,
    seconds: String(Math.round(timeoutMs / 1000)),
  });
}

export function requestCancelledText(): string {
  return i18next.t("errors:request.cancelled", { defaultValue: "Request cancelled" });
}
