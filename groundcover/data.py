"""Read and audit the publisher's original SyntheWorld splits."""
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import NamedTuple
from zipfile import ZipFile

import numpy as np
from PIL import Image

DATASET = "emiliiia/SyntheWorld-Ground-Cover-4Class"
REVISION = "809a459b5cdff5b73586d15b93bd26682a7d71eb"
CLASS_NAMES = ("Other", "Buildings", "Water", "Trees")
IGNORE = 255
SIZE = 512
SPLIT_COUNTS = {"train": 24080, "val": 6020}
MANIFEST_SHA = "15ea8103792d9399242d8c1434c85a46e92aeb342fc4696aeee127853a8926d7"
CLASS_MAP_SHA = "db7273a3966db0ce36fa452377836773b43c8d7b22984c852c81c09736f8b0ec"


class Pair(NamedTuple):
    id: str
    split: str
    image: str
    mask: str
    archive: str


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_name(split, part):
    prefix, total = ("train", 24) if split == "train" else ("validation", 6)
    if part not in range(total):
        raise ValueError(f"Unexpected part in {split}: {part}")
    return f"data/{prefix}-{part:05d}-of-{total:05d}.zip"


def load_pairs(root):
    manifest = root / "pairs.csv"
    if sha256(manifest) != MANIFEST_SHA or sha256(root / "class_map.json") != CLASS_MAP_SHA:
        raise ValueError("Manifest or class map differs from the pinned publisher revision")
    pairs = defaultdict(list)
    seen = set()
    with manifest.open(newline="") as stream:
        for row in csv.DictReader(stream):
            sample_id, split, image, mask = (
                row["id"], row["split"], row["image"], row["mask"]
            )
            match = re.fullmatch(r"(train|val)/(part-(\d{3}))/images/(512-[123]/[\w-]+)\.png", image)
            if (
                match is None or split != match[1] or sample_id != match[4]
                or mask != f"{split}/{match[2]}/masks/{sample_id}.png"
                or sample_id in seen
            ):
                raise ValueError(f"Invalid or duplicate pair: {row}")
            seen.add(sample_id)
            pairs[split].append(Pair(sample_id, split, image, mask, archive_name(split, int(match[3]))))
    if {split: len(items) for split, items in pairs.items()} != SPLIT_COUNTS:
        raise ValueError("Official split sizes did not match")
    return pairs


class SyntheticFiles:
    """Prefer archives, or accept the original extracted directory layout."""

    def __init__(self, root):
        self.root = root
        self.archives = {}

    def read(self, pair):
        archive_path = self.root / pair.archive
        if pair.archive not in self.archives and archive_path.is_file():
            self.archives[pair.archive] = ZipFile(archive_path)
        archive = self.archives.get(pair.archive)
        if archive is None:
            return tuple((self.root / path).read_bytes() for path in (pair.image, pair.mask))
        return archive.read(pair.image), archive.read(pair.mask)


def decode_pair(files, pair):
    try:
        rgb_bytes, mask_bytes = files.read(pair)
        with Image.open(io.BytesIO(rgb_bytes)) as rgb, Image.open(io.BytesIO(mask_bytes)) as mask:
            if (rgb.format, rgb.mode, mask.format, mask.mode) != ("PNG", "RGB", "PNG", "L"):
                raise ValueError("Expected RGB PNG and 8-bit grayscale PNG")
            if rgb.size != (SIZE, SIZE) or mask.size != rgb.size:
                raise ValueError("Expected 512×512 image and aligned mask")
            return np.array(rgb), np.array(mask)
    except Exception as exc:
        raise ValueError(f"{pair.split}/{pair.id}: {exc}") from exc


def audit_shard(root, archive_name, pairs):
    files = SyntheticFiles(root)
    if (root / archive_name).is_file():
        with ZipFile(root / archive_name) as archive:
            actual = Counter(
                entry.filename for entry in archive.infolist()
                if not entry.is_dir() and PurePosixPath(entry.filename).suffix.lower() == ".png"
            )
    else:
        part_root = root / PurePosixPath(pairs[0].image).parts[0] / PurePosixPath(pairs[0].image).parts[1]
        actual = Counter(str(path.relative_to(root)) for path in part_root.rglob("*.png"))
    expected = Counter(path for pair in pairs for path in (pair.image, pair.mask))
    if actual != expected:
        raise ValueError(f"{archive_name}: {sum((expected - actual).values())} missing and "
                         f"{sum((actual - expected).values())} extra or duplicate PNG entries")
    counts = np.zeros(256, dtype=np.int64)
    rgb_hashes = set()
    try:
        for pair in pairs:
            rgb, mask = decode_pair(files, pair)
            counts += np.bincount(mask.ravel(), minlength=256)
            rgb_hashes.add(hashlib.sha256(rgb).digest())
    finally:
        for archive in files.archives.values():
            archive.close()
    if np.any(counts[4:IGNORE]):
        raise ValueError(f"{archive_name}: illegal mask IDs {np.flatnonzero(counts[4:IGNORE]) + 4}")
    return counts, rgb_hashes


def source_state(root, pairs_by_split):
    """Fingerprint file sizes and mtimes so a report cannot bless a changed dataset."""
    groups = defaultdict(list)
    for pairs in pairs_by_split.values():
        for pair in pairs:
            groups[pair.archive].extend((pair.image, pair.mask))
    digest = hashlib.sha256()
    for name, members in sorted(groups.items()):
        paths = [name] if (root / name).is_file() else members
        for relative in paths:
            info = (root / relative).stat()
            digest.update(f"{relative}\0{info.st_size}\0{info.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def audit(root, output, workers):
    pairs_by_split = load_pairs(root)
    files_before = source_state(root, pairs_by_split)
    groups = defaultdict(list)
    for pairs in pairs_by_split.values():
        for pair in pairs:
            groups[pair.archive].append(pair)
    hashes = defaultdict(set)
    totals = defaultdict(lambda: np.zeros(256, dtype=np.int64))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            name: executor.submit(audit_shard, root, name, pairs)
            for name, pairs in groups.items()
        }
        for name, future in futures.items():
            counts, rgb_hashes = future.result()
            split = groups[name][0].split
            totals[split] += counts
            hashes[split].update(rgb_hashes)
            print(f"Verified {name}: {len(groups[name])} pairs", flush=True)
    if source_state(root, pairs_by_split) != files_before:
        raise ValueError("Dataset files changed during the audit; repeat the audit")
    overlap = len(hashes["train"] & hashes["val"])
    if overlap:
        raise ValueError(f"{overlap} identical decoded RGB images across train and val")
    summary = {"dataset": DATASET, "revision": REVISION, "manifest_sha256": MANIFEST_SHA,
               "root": str(root.resolve()), "image_size": [SIZE, SIZE], "cross_split_rgb_duplicates": overlap,
               "source_state_sha256": files_before,
               "splits": {}}
    for split, counts in totals.items():
        total = int(counts.sum())
        valid = total - int(counts[IGNORE])
        if not valid:
            raise ValueError(f"{split} has no evaluable pixels")
        summary["splits"][split] = {
            "pairs": SPLIT_COUNTS[split], "unique_rgb": len(hashes[split]),
            "pixels": total, "valid_pixels": valid,
            "classes": {
                str(i): {"name": name, "pixels": int(counts[i]),
                         "fraction_all": int(counts[i]) / total,
                         "fraction_valid": int(counts[i]) / valid if i != IGNORE else None}
                for i, name in zip((*range(4), IGNORE), (*CLASS_NAMES, "Ignore"))
            },
        }
    write_json(output, summary)
    return summary


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
