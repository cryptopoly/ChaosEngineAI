"""Source text run inside the snapshot-download subprocess so a paused download resumes.

huggingface_hub 1.x writes every download to ``<etag>.<random>.incomplete`` and never reuses it, so a download
that was paused (the process is stopped) restarted every file from zero and left the old partial behind
(FU-275). This text swaps the library's private ``_download_to_tmp_and_move`` for a wrapper: with no partial it
calls the original (fast path, xet storage); with a partial from an earlier run it keeps the largest one, drops
the rest, cuts a safety margin off the end (the storage client may write ahead of what was flushed) and fetches
the remainder with an HTTP range request, checking the finished file against its SHA-256 name when it has one.
It runs as a string because the subprocess starts with ``python -c`` and cannot import this package. If the
library moves the private function or changes its parameters, the wrapper is simply not installed and downloads
behave as before.

A lost connection (MS-08): the library deletes the file of a fresh download that fails, so its bytes are given a name
the next try finds, and a process that ends because of the connection says so with its exit code, so the caller can
tell a try worth repeating from a refusal (gated, not found, disk full). When the Hub does not answer at all, the
library takes a folder that is there for the whole model, also when it holds one file of it: the process then ends too.
"""

CONNECTION_LOST_EXIT = 75  # EX_TEMPFAIL: "try again later"

HF_RESUME_PATCH = '''
import glob, hashlib, inspect, os, sys
_RESUME_PARAMS = ("incomplete_path", "destination_path", "url_to_download", "headers", "expected_size", "filename",
                  "force_download", "etag", "xet_file_data", "tqdm_class")
try:
    import huggingface_hub.file_download as _fd
    _orig_dl = _fd._download_to_tmp_and_move
    # The library calls it by keyword and the wrapper passes all ten on: any other signature (0.x has
    # ``proxies``, early 1.x no ``tqdm_class``) would make every download fail, so leave those alone.
    if tuple(inspect.signature(_orig_dl).parameters) != _RESUME_PARAMS:
        _orig_dl = None
except Exception:
    _fd = _orig_dl = None
_SAFETY = 32 * 1024 * 1024
def _resumable(incomplete_path, destination_path, url_to_download, headers, expected_size, filename, force_download, etag, xet_file_data, tqdm_class=None):
    if destination_path.exists() and not force_download:
        return
    args = (incomplete_path, destination_path, url_to_download, headers, expected_size, filename, force_download, etag, xet_file_data, tqdm_class)
    stem = os.path.splitext(str(incomplete_path))[0]
    parts = [p for p in glob.glob(glob.escape(stem) + ".*incomplete") if os.path.isfile(p)]
    best = max(parts, key=os.path.getsize, default=None)
    for p in parts:
        if p != best:
            try: os.unlink(p)
            except OSError: pass
    size = os.path.getsize(best) if best else 0
    if best is None or size <= _SAFETY or (expected_size is not None and size > expected_size):
        if best:
            try: os.unlink(best)
            except OSError: pass
        return _orig_dl(*args)
    if best != str(incomplete_path):
        os.replace(best, incomplete_path)
    keep = size - _SAFETY
    with open(incomplete_path, "r+b") as f:
        f.truncate(keep)
        f.seek(keep)
        _fd.http_get(url_to_download, f, headers=headers, expected_size=expected_size, resume_size=keep, tqdm_class=tqdm_class)
    name = destination_path.name
    if len(name) == 64 and all(c in "0123456789abcdef" for c in name):
        digest = hashlib.sha256()
        with open(incomplete_path, "rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != name:
            os.unlink(incomplete_path)
            raise OSError("Resumed download of " + filename + " failed its checksum; it will restart from zero.")
    _fd._chmod_and_move(incomplete_path, destination_path)
_get = getattr(_fd, "http_get", None)
def _keep_partial(url, temp_file, **kwargs):
    try:
        return _get(url, temp_file, **kwargs)
    except Exception as exc:
        if getattr(exc, "errno", None) != 28 and temp_file.tell() > _SAFETY:
            name = str(temp_file.name)
            for keep in (os.replace, os.link):  # Windows renames no open file, but links it
                try:
                    keep(name, name[: -len(".incomplete")] + "k.incomplete")
                    break
                except OSError:
                    pass
        raise
if _orig_dl is not None:
    _fd._download_to_tmp_and_move = _resumable
    _fd.http_get = _keep_partial
def _connection_lost(exc):
    chain = []
    while exc is not None and exc not in chain:
        chain.append(exc)
        exc = exc.__cause__ or exc.__context__
    if any(getattr(e, "errno", None) == 28 or "CERTIFICATE_VERIFY_FAILED" in str(e) for e in chain):
        return False
    for e in chain:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status is not None:
            return status >= 500 or status in (408, 429)
        names = {c.__name__ for c in type(e).__mro__}
        if names & {"TransportError", "ConnectionError", "Timeout", "gaierror"} or str(e).startswith("Consistency check failed"):
            return True
    return False
def _end(kind, exc, trace):
    sys.__excepthook__(kind, exc, trace)
    if _connection_lost(exc):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(75)
sys.excepthook = _end
try:
    from huggingface_hub import HfApi as _Api
    _repo_info = _Api.repo_info
except (ImportError, AttributeError):
    _Api = None
def _asked(self, *args, **kwargs):
    try:
        return _repo_info(self, *args, **kwargs)
    except Exception as exc:
        if _connection_lost(exc):
            _end(type(exc), exc, exc.__traceback__)
        raise
if _Api is not None:
    _Api.repo_info = _asked
'''
