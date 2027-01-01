"""CPU-only interlock. Never import a compute library in this module."""
import os
import subprocess
from pathlib import Path


def require_gpu():
    """Check the revision authorized in the current manual, interactive run."""
    revision = os.environ.get("NETERO_REVIEWED_SHA", "")
    if os.environ.get("CI") or len(revision) != 40:
        raise RuntimeError("GPU disabled pending explicit owner review in chat")
    root = Path(os.environ.get("NETERO_REVIEWED_TREE", ".")).resolve()

    if root != Path(__file__).resolve().parents[1]:
        raise RuntimeError("GPU disabled: run the harness from the reviewed checkout")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if git("rev-parse", "HEAD") != revision or git("status", "--porcelain"):
        raise RuntimeError("GPU disabled: reviewed revision or tree has changed")
    if os.environ.get("NETERO_OWNER_DIRECTIVE") != "GPU実行承認 " + revision:
        raise RuntimeError("GPU disabled: missing revision-specific owner instruction")
