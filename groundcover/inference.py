"""Unlabeled image inference and template-driven RLE submissions."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image, ImageOps

from . import COURSE_EXPERIMENT
from .data import CLASS_NAMES, SIZE, write_json
from .official import SUBMISSION_COLUMNS
from .train import evaluation_model

PALETTE = np.array([[176, 171, 159], [230, 95, 75], [65, 156, 225], [49, 129, 76]],
                   dtype=np.uint8)
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def image_index(root):
    files = {}
    if not root.is_dir():
        raise ValueError(f"Image directory does not exist: {root}")
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_TYPES or not path.is_file():
            continue
        if path.stem in files:
            raise ValueError(f"Duplicate image identifier: {path.stem}")
        files[path.stem] = path
    if not files:
        raise ValueError(f"No images found in {root}")
    return files


def rle(mask, order="F"):
    # The evaluation text says F, but the starter uses C; preserve both for comparison.
    pixels = np.r_[False, mask.ravel(order=order), False]
    runs = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs)) or " "


def read_template(template, ids):
    with template.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        if headers is None or set(headers) != set(SUBMISSION_COLUMNS) or len(headers) != len(SUBMISSION_COLUMNS):
            raise ValueError("Expected sample submission columns id,class,predicted")
        order = []
        seen = defaultdict(set)
        for row in reader:
            image_id, _, suffix = row["id"].rpartition("_")
            label = int(row["class"])
            if image_id not in ids or suffix != str(label) or label not in range(len(CLASS_NAMES)):
                raise ValueError(f"Template ID/class does not match input images: {row['id']}")
            if label in seen[image_id]:
                raise ValueError(f"Duplicate submission row: {row['id']}")
            seen[image_id].add(label)
            order.append((row["id"], image_id, label))
    if set(seen) != set(ids) or any(len(labels) != len(CLASS_NAMES) for labels in seen.values()):
        raise ValueError("Template must cover exactly the input images and all four classes per image")
    return headers, order


def submission(template, masks, output, rle_order="F"):
    headers, order = read_template(template, masks)
    encoded = {}
    for image_id, path in masks.items():
        with Image.open(path) as img:
            mask = np.array(img)
            if img.mode != "L" or not (mask < len(CLASS_NAMES)).all():
                raise ValueError(f"Expected single-channel 0–3 predictions: {path}")
        encoded[image_id] = [rle(mask == label, rle_order) for label in range(len(CLASS_NAMES))]
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_name(output.name + ".part")
    with part.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        for sample_id, image_id, label in order:
            writer.writerow({"id": sample_id, "class": label, "predicted": encoded[image_id][label]})
    part.replace(output)
    return len(order)


def reencode(args):
    summary = json.loads((args.source / "inference.json").read_text())
    if summary["split"] != "real_test":
        raise ValueError("Only saved real_test predictions can be re-encoded")
    masks = image_index(args.source / "masks")
    args.output.mkdir(parents=True, exist_ok=False)
    summary.update(rle_order=args.rle_order, rle_source=str(args.source.resolve()))
    summary["submission_rows"] = submission(args.sample_submission, masks, args.output / "submission.csv",
                                            args.rle_order)
    write_json(args.output / "inference.json", summary)


def predict_logits(model, rgb, output_size, tta):
    logits = model(rgb, output_size=output_size)
    if tta == "hflip":
        flipped = model(rgb.flip(-1), output_size=output_size)
        logits = (logits + flipped.flip(-1)) * 0.5
    return logits


@torch.inference_mode()
def infer(args):
    images = image_index(args.images)
    if args.split == "real_test":
        read_template(args.sample_submission, images)
    model, state = evaluation_model(args)
    if state["setup"]["experiment"] != COURSE_EXPERIMENT or state["epoch"] < 1:
        raise ValueError("Real-world inference requires a trained full-data scratch checkpoint")
    output = args.output
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "predictions"
        staging.mkdir()
        infer_images(model, state, args, images, staging)
        staging.rename(output)


def infer_images(model, state, args, images, output):
    masks = output / "masks"
    masks.mkdir()
    previews = output / "previews"
    if args.previews:
        previews.mkdir()
    sizes = {}
    predicted = {}
    class_pixels = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    for index, (image_id, path) in enumerate(images.items()):
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        resized = image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        rgb = torch.from_numpy(np.array(resized)).permute(2, 0, 1).unsqueeze(0).to(args.device)
        logits = predict_logits(model, rgb, (height, width), args.tta)
        mask = logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
        class_pixels += np.bincount(mask.ravel(), minlength=len(CLASS_NAMES))
        predicted[image_id] = masks / f"{image_id}.png"
        Image.fromarray(mask).save(predicted[image_id])
        if index < args.previews:
            color = Image.fromarray(PALETTE[mask])
            overlay = Image.blend(image, color, 0.5)
            for panel in (image, overlay, color):
                panel.thumbnail((600, 600))
            triptych = Image.new("RGB", (image.width * 3, image.height))
            for column, panel in enumerate((image, overlay, color)):
                triptych.paste(panel, (column * image.width, 0))
            triptych.save(previews / f"{image_id}.png")
        sizes[f"{width}x{height}"] = sizes.get(f"{width}x{height}", 0) + 1
    summary = {"split": args.split, "images": len(images), "original_dimensions": sizes,
               "checkpoint_epoch": state["epoch"], "labels": False, "tta": args.tta,
               "experiment": "course_only_not_kaggle_score", "model_setup": state["setup"],
               "predicted_class_pixels": dict(zip(CLASS_NAMES, class_pixels.tolist()))}
    if args.split == "real_test":
        summary["rle_order"] = args.rle_order
        summary["submission_rows"] = submission(args.sample_submission, predicted, output / "submission.csv",
                                                args.rle_order)
    write_json(output / "inference.json", summary)
    print(summary, flush=True)
