"""Where model files live.

Everything under models/ can stay in the repo, or be moved to another drive.
model_path() looks in the repo first, then in the archive root, so a folder can
move between the two without any code change.

The archive root mirrors the contents of models/ and is per-machine. Set it with
either of these (the environment variable wins):
  - environment variable UTTT_MODEL_ARCHIVE
  - a one-line file, model_archive.local.txt, in the repo root (gitignored)
"""

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHIVE_ENV = "UTTT_MODEL_ARCHIVE"
ARCHIVE_FILE = os.path.join(REPO_ROOT, "model_archive.local.txt")

LOTTERY_NO_TOUCHY = (
    "lottery", "4096-3072-2048-1024-512-256-81", "several_weeks_no_touchy.pt")


def archive_root():
    """The configured archive root, or None when there is none."""
    root = os.environ.get(ARCHIVE_ENV, "").strip()
    if not root and os.path.isfile(ARCHIVE_FILE):
        with open(ARCHIVE_FILE, encoding="utf-8-sig") as f:
            root = f.read().strip()
    return root or None


def model_path(*parts):
    """Resolve a file or folder under models/, e.g. model_path("lottery", "x.pt").

    Falls back to the in-repo path when it exists in neither place, so callers
    report a missing model exactly as they did before.
    """
    local = os.path.join("models", *parts)
    if os.path.exists(os.path.join(REPO_ROOT, local)):
        return local
    root = archive_root()
    if root:
        archived = os.path.join(root, *parts)
        if os.path.exists(archived):
            return archived
    return local
