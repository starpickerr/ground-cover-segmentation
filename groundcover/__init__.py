"""Course ground-cover segmentation package."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("GROUNDCOVER_ROOT", "/nfs_share/xiongyiran/ground-cover-segmentation")).expanduser()
