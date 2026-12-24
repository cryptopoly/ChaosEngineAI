"""SND-14: why a step of a pack install failed, read from its last lines (pip on each system, the Hugging Face client)."""

from __future__ import annotations

import unittest

from backend_service.helpers.pack_install_job import CAUSES, PackInstallJob, StepFailed, known_cause

RETRY = ("WARNING: Retrying (Retry(total={left}, connect=None, read=None, redirect=None, status=None)) after connection "
         "broken by 'NewConnectionError(\"HTTPSConnection(host='pypi.org', port=443): Failed to establish a new connection: "
         "{why}\")': /simple/torch/")
NOTHING_FOUND = ("ERROR: Could not find a version that satisfies the requirement torch==2.15 (from versions: none)\n"
                 "ERROR: No matching distribution found for torch==2.15")


def no_server(why: str) -> str:
    return "\n".join([*(RETRY.format(left=left, why=why) for left in range(4, -1, -1)), NOTHING_FOUND])


CASES = [
    ("offline", "no network, macOS", no_server("[Errno 8] nodename nor servname provided, or not known")),
    ("offline", "no network, Linux", no_server("[Errno -2] Name or service not known")),
    ("offline", "no network, Windows", no_server("[Errno 11001] getaddrinfo failed")),
    ("offline", "a file that stops halfway", "Downloading torch-2.15.whl (900 MB)\npip._vendor.urllib3.exceptions.ReadTimeoutError: "
                                             "HTTPSConnectionPool(host='files.pythonhosted.org', port=443): Read timed out."),
    ("offline", "Hugging Face", "An error happened while trying to locate the file on the Hub and we cannot find the requested files "
                                "in the local cache. Please check your connection and try again."),
    ("disk-full", "macOS and Linux", "Installing collected packages: torch\nERROR: Could not install packages due to an OSError: "
                                     "[Errno 28] No space left on device"),
    ("disk-full", "Windows", "ERROR: Could not install packages due to an OSError: [WinError 112] There is not enough space on the disk"),
    ("no-version", "the server lists others", "ERROR: Could not find a version that satisfies the requirement mlx==9 (from versions: 0.29.0, 0.30.1)\n"
                                              "ERROR: No matching distribution found for mlx==9"),
    ("no-version", "one lost connection, then an answer", RETRY.format(left=4, why="[Errno 54] Connection reset by peer")
     + "\nERROR: Could not find a version that satisfies the requirement mlx==9 (from versions: 0.29.0)"),
    ("no-version", "nothing for this system", NOTHING_FOUND),
    (None, "a build that breaks", "error: subprocess-exited-with-error\nclang: error: linker command failed with exit code 1"),
    (None, "nothing said", ""),
    (None, "an old lost connection", "\n".join([RETRY.format(left=4, why="[Errno 8] x"), *["Collecting x"] * 40, "Segmentation fault"])),
]


class KnownCauseTests(unittest.TestCase):
    def test_each_cause_is_found_and_nothing_else_is_guessed(self) -> None:
        for code, name, output in CASES:
            with self.subTest(name):
                self.assertEqual(known_cause(output), code)

    def test_an_error_of_the_app_itself_is_named_too_and_any_other_stays_as_it_is(self) -> None:
        for error, code in ((OSError(28, "No space left on device"), "disk-full"),
                            (RuntimeError("Kokoro voice files: HTTPSConnectionPool(host='huggingface.co'): Max retries exceeded"), "offline"),
                            (StepFailed("`pip` exited with code 1.", NOTHING_FOUND), "no-version"),
                            (RuntimeError("Only 3.1 GB free; the voice runtime needs about 4 GB."), None)):
            with self.subTest(str(error)):
                job = PackInstallJob()
                with job.steps():
                    raise error
                self.assertEqual((job.phase, job.error, job.error_code, job.error_details),
                                 ("error", CAUSES[code], code, str(error)) if code else ("error", str(error), None, None))


if __name__ == "__main__":
    unittest.main()
