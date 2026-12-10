"""Course ground-cover segmentation package."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("GROUNDCOVER_ROOT", "/nfs_share/xiongyiran/ground-cover-segmentation")).expanduser()
MODEL = "scratch-unet-v1"
INITIALIZATION = "random"
COURSE_EXPERIMENT = "scratch_course_segmentation"
