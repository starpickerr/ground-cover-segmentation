"""Course ground-cover segmentation package."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("GROUNDCOVER_ROOT", "/nfs_share/xiongyiran/ground-cover-segmentation")).expanduser()
MODEL = "scratch-unet-v1"
HRNET = "scratch-hrnet-w18-v1"
DEEPLAB = "scratch-deeplabv3plus-r50"
HRNET_DETAIL = "scratch-hrnet-w18-detail-v1"
MODELS = (MODEL, HRNET, DEEPLAB, HRNET_DETAIL)
INITIALIZATION = "random"
COURSE_EXPERIMENT = "scratch_course_segmentation"
