"""Backfill the first run's live text log into private TensorBoard events."""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

PROGRESS = re.compile(r"^(train|val) (\d+)/\d+ batches \| CE ([\d.]+)")


def add_validation_metrics(writer, record):
    epoch = record["epoch"]
    validation = record["synthetic_validation"]
    writer.add_scalar("synthetic_validation/mean_dice", validation["mean_dice"], epoch)
    for name, score in validation["dice_by_class"].items():
        if score is not None:
            writer.add_scalar(f"synthetic_validation/dice_{name.lower()}", score, epoch)


def relay(log, runs, logdir):
    wrote_metrics = False
    image_splits = set()
    with SummaryWriter(str(logdir), flush_secs=3) as writer, log.open() as stream:
        while len(image_splits) < 2:
            for line in stream:
                match = PROGRESS.match(line)
                if match:
                    split, step, loss = match.groups()
                    writer.add_scalar(f"{split}/cumulative_cross_entropy", float(loss), int(step))
            metrics_path = runs / "baseline/metrics.json"
            if not wrote_metrics and metrics_path.is_file():
                for record in json.loads(metrics_path.read_text())["epochs"]:
                    add_validation_metrics(writer, record)
                wrote_metrics = True
            for split in ("real_val", "real_test"):
                folder = runs / split
                if split in image_splits or not (folder / "inference.json").is_file():
                    continue
                for path in sorted((folder / "previews").glob("*.png")):
                    with Image.open(path) as image:
                        image.thumbnail((1260, 420))
                        writer.add_image(f"{split}/{path.stem}", np.array(image), 1, dataformats="HWC")
                image_splits.add(split)
            writer.flush()
            if len(image_splits) < 2:
                time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--logdir", type=Path, required=True)
    args = parser.parse_args()
    relay(args.log, args.runs, args.logdir)
