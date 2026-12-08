"""The Blender add-on, run inside Blender. Set GCFRAMER_BLENDER to the blender executable (or put blender on the
PATH); skipped otherwise."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLENDER = os.environ.get("GCFRAMER_BLENDER") or shutil.which("blender")


@pytest.mark.skipif(not BLENDER, reason="Blender not found (set GCFRAMER_BLENDER)")
def test_blender_addon(tmp_path):
    import cv2
    os.makedirs(tmp_path / "fire")
    for i in range(4):
        cv2.imwrite(str(tmp_path / "fire" / f"{i:04d}.png"), np.full((32, 16, 3), 60 * i, np.uint8))
    parent = tmp_path / "addon"
    parent.mkdir()
    os.symlink(os.path.join(ROOT, "blender"), parent / "gcframer_addon")
    env = dict(os.environ, PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    p = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                        os.path.join(ROOT, "tests", "blender", "addon_check.py"), "--", str(parent), str(tmp_path)],
                       capture_output=True, text=True, env=env, timeout=600)
    assert p.returncode == 0 and "ADDON CHECK OK" in p.stdout, p.stdout[-3000:] + p.stderr[-3000:]


def test_addon_version_matches_package():
    tomllib = pytest.importorskip("tomllib")          # Python 3.11+
    import gcframer
    with open(os.path.join(ROOT, "blender", "blender_manifest.toml"), "rb") as f:
        assert tomllib.load(f)["version"] == gcframer.__version__
