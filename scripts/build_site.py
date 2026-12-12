"""Assemble the Pages site: site/ (page, network code, spring data) and docs/data."""

import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "_site"
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(root / "site", out)
shutil.copytree(root / "docs" / "data", out / "data", dirs_exist_ok=True)
print(f"built {out}")
