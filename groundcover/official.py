"""Stage the two image-only splits from the official Kaggle archive."""
import csv
import hashlib
import io
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from .data import CLASS_NAMES, sha256, write_json

STARTER = "archive/test_segmentation.py"
STARTER_SHA256 = "1ebc763fdec835f492cd15ff101d060dc5822cf289e6cbe691b06a99223a2eb8"
SUBMISSION_COLUMNS = ("id", "class", "predicted")
SPLITS = {
    "real_val": ("Allowed_in_the_VAL_folder_ONLY/Allowed_in_the_VAL_folder_ONLY", 100),
    "real_test": ("archive/testing_images/Color_Images", 946),
}


def prepare_kaggle(args):
    output = args.output
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive, TemporaryDirectory(dir=output.parent) as temporary:
        starter_sha = hashlib.sha256(archive.read(STARTER)).hexdigest()
        if starter_sha != STARTER_SHA256:
            raise ValueError("The official starter changed; verify its CSV contract before using this archive")
        stage = Path(temporary) / "ready"
        stage.mkdir()
        summary = {"archive_sha256": sha256(args.archive), "starter": STARTER,
                   "starter_sha256": starter_sha, "splits": {}}
        for split, (prefix, expected) in SPLITS.items():
            folder = stage / split
            folder.mkdir()
            dimensions = Counter()
            ids = set()
            for member in archive.infolist():
                path = PurePosixPath(member.filename)
                if str(path.parent) != prefix or path.suffix.lower() != ".png":
                    continue
                if path.stem in ids:
                    raise ValueError(f"Duplicate {split} image: {path.name}")
                ids.add(path.stem)
                contents = archive.read(member)
                with Image.open(io.BytesIO(contents)) as image:
                    if image.mode != "RGB" or image.format != "PNG":
                        raise ValueError(f"Invalid {split} image: {path.name}")
                    image.load()
                    dimensions[f"{image.width}x{image.height}"] += 1
                (folder / path.name).write_bytes(contents)
            if len(ids) != expected:
                raise ValueError(f"Expected {expected} images for {split}, found {len(ids)}")
            summary["splits"][split] = {"images": len(ids), "original_dimensions": dict(dimensions),
                                        "archive_folder": prefix, "labels": False}
            if split == "real_test":
                # Kaggle includes a starter, not a sample CSV. Derive row order and
                # IDs from that starter, keeping the placeholders out of predictions.
                with (stage / "submission_template.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(SUBMISSION_COLUMNS)
                    writer.writerows(
                        (f"{image_id}_{label}", label, " ")
                        for image_id in sorted(ids)
                        for label in range(len(CLASS_NAMES))
                    )
                summary["submission_template_rows"] = len(ids) * len(CLASS_NAMES)
        write_json(stage / "inventory.json", summary)
        stage.rename(output)
    print(f"Verified and prepared {output}: 100 unlabeled validation and 946 unlabeled test images.", flush=True)
