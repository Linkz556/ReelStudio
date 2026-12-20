"""Videos in from another device, reels out to it: the file-name rules.

Pure functions (no IO) - the server does the reading and writing (server.py, "transfer").
A name that arrives with an upload is text from another machine; a title that becomes a
download's file name was written by a model. Neither is trusted.

Invariants
  U1  safe_name(x) is one plain file name whatever x is: no / \\ NUL or control characters,
      none of < > : " | ? *, it does not start with a dot or a space, its extension is a video
      extension (lower case), and it is at most MAX_NAME_BYTES bytes in UTF-8. Text that is
      not the name of a video raises ValueError - it never returns something else.
  U2  safe_name is idempotent: safe_name(safe_name(x)) == safe_name(x).
  U3  free_name(name, taken) is not in `taken` (compared without case, as Windows and macOS
      disks do), keeps name's extension, and is `name` itself whenever that is free.
  U4  an Insta360 file (.insv / .lrv) is stored under the name it was sent with or not at all:
      safe_name leaves a camera-written name alone, and upload_name never adds " (2)" to one -
      the camera's files are paired by name (app/insta360.py), so a renamed one loses its
      partner. A name that is taken raises NameTaken.
  D1  download_name(title, slug) is one plain file name ending in ".mp4", never empty, at
      most MAX_NAME_BYTES bytes, whatever the title is.
"""
from __future__ import annotations

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".m4v", ".webm", ".avi", ".insv", ".lrv")      # the same set as core.VIDEO_EXT
PAIRED_EXT = (".insv", ".lrv")          # Insta360: files that belong together by name (U4)
MAX_NAME_BYTES = 200          # under the 255-byte limit of every common filesystem, with room for " (2)"
_FORBIDDEN = '<>:"|?*/\\'


def _clean(text: str) -> str:
    """Printable characters only, none a filesystem refuses, runs of spaces made one."""
    kept = "".join(c if c.isprintable() and c not in _FORBIDDEN else " " for c in text)
    return " ".join(kept.split())


def _fit(stem: str, room: int) -> str:
    """`stem` cut to at most `room` UTF-8 bytes, never in the middle of a character."""
    while len(stem.encode("utf-8")) > room:
        stem = stem[:-1]
    return stem.strip(" .")


def safe_name(name, exts=VIDEO_EXT) -> str:
    """U1/U2: the file name an uploaded video is stored under."""
    if not isinstance(name, str):
        raise ValueError("the upload needs a file name")
    base = name.replace("\\", "/").rsplit("/", 1)[-1]           # some browsers send a whole path
    stem, dot, ext = _clean(base).rpartition(".")
    ext = "." + ext.strip().lower()
    if not dot or ext not in exts:
        raise ValueError("only video files can be uploaded (" + ", ".join(e[1:] for e in exts) + ")")
    stem = _fit(stem.strip(" ."), MAX_NAME_BYTES - len(ext) - 8) or "video"
    return stem + ext


def free_name(name: str, taken) -> str:
    """U3: `name`, or `name (2)`, `name (3)` ... - the first one no file has yet."""
    low = {t.lower() for t in taken}
    if name.lower() not in low:
        return name
    stem, _, ext = name.rpartition(".")
    n = 2
    while f"{stem} ({n}).{ext}".lower() in low:
        n += 1
    return f"{stem} ({n}).{ext}"


class NameTaken(ValueError):
    """The upload would need another name, and its kind of file must keep the one it has (U4)."""


def upload_name(name: str, taken) -> str:
    """U3/U4: the name an upload is stored under, next to the files in `taken`."""
    if not name.lower().endswith(PAIRED_EXT):
        return free_name(name, taken)
    if name.lower() in {t.lower() for t in taken}:
        raise NameTaken(f"{name} is already in the Inbox. Insta360 files are paired by their names, so it is "
                        "not renamed - run or remove the one in the Inbox first, then send it again")
    return name


def download_name(title, slug) -> str:
    """D1: the file name a finished reel is saved under on the device that downloads it."""
    for text in (title, slug):
        stem = _fit(_clean(text).strip(" ."), MAX_NAME_BYTES - 4) if isinstance(text, str) else ""
        if stem:
            return stem + ".mp4"
    return "reel.mp4"
