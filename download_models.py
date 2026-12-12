"""Download verified v1.0-course weights without starting training or uploading predictions."""
import argparse
import hashlib
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RELEASE = "https://github.com/starpickerr/ground-cover-segmentation/releases/download/v1.0-course"
GROUPS = ("presentation", "supplementary")


def install(group, output, checksums):
    filename = f"{group}-models.zip"
    expected = checksums[filename]
    target = output / group
    if target.exists():
        if (target / ".archive-sha256").is_file() and (target / ".archive-sha256").read_text().strip() == expected:
            print(f"Already installed: {target}")
            return
        raise FileExistsError(f"Will not overwrite {target}; choose a different --output directory")

    with tempfile.TemporaryDirectory(dir=output) as temporary:
        archive = Path(temporary) / filename
        digest = hashlib.sha256()
        print(f"Downloading {filename} ...", flush=True)
        with urllib.request.urlopen(f"{RELEASE}/{filename}", timeout=120) as response, archive.open("wb") as dest:
            while block := response.read(1024 * 1024):
                dest.write(block)
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {filename}")
        staging = Path(temporary) / "weights"
        with zipfile.ZipFile(archive) as package:
            package.extractall(staging)
        (staging / ".archive-sha256").write_text(expected + "\n")
        staging.rename(target)
        print(f"Installed: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", default="presentation", choices=(*GROUPS, "all"))
    parser.add_argument("--output", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    manifest = ROOT / "release-data/report/checkpoints.sha256"
    checksums = {name: digest for digest, name in (line.split() for line in manifest.read_text().splitlines())}
    args.output.mkdir(parents=True, exist_ok=True)
    for group in GROUPS if args.group == "all" else [args.group]:
        install(group, args.output, checksums)


if __name__ == "__main__":
    main()
