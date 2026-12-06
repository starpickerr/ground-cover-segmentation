"""Training and evaluation on the original, labeled synthetic splits only."""
import fcntl
import json
import math
import random
import time
from contextlib import ExitStack
from functools import partial

import numpy as np
import torch
import transformers
from PIL import Image, ImageEnhance
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .data import (
    CLASS_NAMES, IGNORE, MANIFEST_SHA, REVISION, SPLIT_COUNTS, SyntheticFiles,
    decode_pair, load_pairs, sha256, source_state, write_json,
)
from .model import LinearSegmenter


class SyntheticDataset(Dataset):
    def __init__(self, root, pairs, color_jitter=0.0, seed=0):
        self.files = SyntheticFiles(root)
        self.pairs = pairs
        self.color_jitter = color_jitter
        self.seed = seed

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        rgb, mask = decode_pair(self.files, self.pairs[index])
        if self.color_jitter:
            # Independent of worker count and reproducible when resuming an epoch.
            rng = random.Random(f"{self.seed}:{index}")
            image = Image.fromarray(rgb)
            for adjust in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                image = adjust(image).enhance(1 + rng.uniform(-self.color_jitter, self.color_jitter))
            rgb = np.array(image)
        return torch.from_numpy(rgb).permute(2, 0, 1), torch.from_numpy(mask)


def synthetic_splits(root, audit_path, smoke):
    pairs = load_pairs(root)
    if smoke:
        subsets = {}
        for split, items in pairs.items():
            shard = items[0].archive
            first_shard = [pair for pair in items if pair.archive == shard]
            # Even debug runs check the files actually used, but do not claim a full audit.
            selected = first_shard[:smoke]
            files = SyntheticFiles(root)
            try:
                for pair in selected:
                    _, mask = decode_pair(files, pair)
                    if not ((mask < len(CLASS_NAMES)) | (mask == IGNORE)).all():
                        raise ValueError(f"{pair.id}: illegal label")
            finally:
                for archive in files.archives.values():
                    archive.close()
            subsets[split] = selected
        return subsets
    report = json.loads(audit_path.read_text())
    if (
        report.get("revision") != REVISION or report.get("manifest_sha256") != MANIFEST_SHA
        or report.get("root") != str(root.resolve()) or report.get("cross_split_rgb_duplicates") != 0
        or report.get("source_state_sha256") != source_state(root, pairs)
        or {name: split["pairs"] for name, split in report["splits"].items()} != SPLIT_COUNTS
    ):
        raise ValueError("Full dataset audit is missing or does not match this dataset")
    return pairs


def loader(root, pairs, args, shuffle=False, seed=0):
    color_jitter = args.color_jitter if shuffle else 0.0
    return DataLoader(
        SyntheticDataset(root, pairs, color_jitter, seed), batch_size=args.batch_size,
        shuffle=shuffle, generator=torch.Generator().manual_seed(seed),
        num_workers=args.workers, pin_memory=args.device.startswith("cuda"),
    )


def new_model(args):
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; choose --device cpu or fix the CUDA environment")
    if args.precision == "bf16" and (
        not args.device.startswith("cuda") or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("bf16 here requires a CUDA device with native bf16; use --precision fp32")
    return LinearSegmenter(args.model_dir, args.device, args.precision, args.backbone, args.head)


def soft_dice_loss(logits, target, class_ids):
    ground_truth = target.unsqueeze(1) == class_ids
    probabilities = logits.softmax(dim=1) * (target.unsqueeze(1) != IGNORE)
    axes = (0, 2, 3)
    present = ground_truth.sum(dim=axes)
    intersection = (probabilities * ground_truth).sum(dim=axes)
    scores = (2 * intersection + 1e-6) / (probabilities.sum(dim=axes) + present + 1e-6)
    valid_classes = present > 0
    return ((1 - scores) * valid_classes).sum() / valid_classes.sum().clamp_min(1)


def cosine_lr(peak, steps_per_epoch, epochs, step):
    warmup = max(1, steps_per_epoch // 4)
    if step < warmup:
        return peak * (0.1 + 0.9 * step / warmup)
    progress = (step - warmup) / max(1, steps_per_epoch * epochs - warmup - 1)
    return peak * (0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2)


def epoch(model, batches, device, optimizer=None, writer=None, step_offset=0,
          dice_weight=0.0, learning_rate=None):
    training = optimizer is not None
    model.train(training)
    num_classes = len(CLASS_NAMES)
    n_valid = 0
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    total_dice = torch.zeros_like(total_loss) if dice_weight else None
    # Rows are ground truth, columns are prediction.
    conf = torch.zeros((num_classes, num_classes), device=device, dtype=torch.int64)
    class_ids = torch.arange(num_classes, device=device).view(1, -1, 1, 1)
    started = time.monotonic()
    with torch.set_grad_enabled(training):
        for step, (rgb, mask) in enumerate(batches, start=1):
            valid = int(torch.count_nonzero(mask != IGNORE))
            if not valid:
                continue
            rgb = rgb.to(device, non_blocking=True)
            target = mask.to(device, dtype=torch.long, non_blocking=True)
            logits = model(rgb)
            loss = F.cross_entropy(logits, target, ignore_index=IGNORE, reduction="sum")
            if training:
                if learning_rate is not None:
                    for group in optimizer.param_groups:
                        group["lr"] = learning_rate(step_offset + step - 1)
                optimizer.zero_grad(set_to_none=True)
                objective = loss / valid
                if dice_weight:
                    dice_loss = soft_dice_loss(logits, target, class_ids)
                    objective = objective + dice_weight * dice_loss
                    total_dice += dice_loss.detach().double() * valid
                objective.backward()
                optimizer.step()
            else:
                pred = logits.argmax(1, keepdim=True)
                gt = target.unsqueeze(1) == class_ids
                for label in range(num_classes):
                    conf[label] += ((pred == class_ids) & gt[:, label:label + 1]).sum((0, 2, 3))
            total_loss += loss.detach().double()
            n_valid += valid
            if step % 100 == 0:
                split = "train" if training else "val"
                average = float(total_loss) / n_valid
                print(f"{split} {step}/{len(batches)} batches | "
                      f"CE {average:.5f} | {time.monotonic() - started:.1f}s", flush=True)
                if writer is not None:
                    writer.add_scalar(f"{split}/cumulative_cross_entropy", average, step_offset + step)
                    if learning_rate is not None:
                        writer.add_scalar("train/learning_rate", optimizer.param_groups[0]["lr"],
                                          step_offset + step)
    if not n_valid:
        raise ValueError("No non-ignored pixels in this split")
    metrics = {"pairs": len(batches.dataset), "valid_pixels": n_valid,
               "cross_entropy": float(total_loss) / n_valid, "seconds": time.monotonic() - started}
    if total_dice is not None:
        metrics["soft_dice_loss"] = float(total_dice) / n_valid
    if learning_rate is not None:
        metrics["last_learning_rate"] = optimizer.param_groups[0]["lr"]
    if not training:
        metrics.update(dice(conf.cpu()))
    return metrics


def dice(confusion):
    intersection = confusion.diag()
    counts = confusion.sum(0) + confusion.sum(1)
    scores = [2 * int(hit) / int(total) if total else None for hit, total in zip(intersection, counts)]
    defined = [score for score in scores if score is not None]
    return {
        "mean_dice": sum(defined) / len(defined) if defined else None,
        "dice_by_class": dict(zip(CLASS_NAMES, scores)),
        "confusion_matrix": confusion.tolist(),
    }


def atomic_checkpoint(path, payload):
    part = path.with_name(path.name + ".part")
    torch.save(payload, part)
    part.replace(path)


def load_head(model, checkpoint):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state["setup"]["weights_sha256"] != model.weights.sha256:
        raise ValueError("Checkpoint was trained with a different backbone")
    if state["setup"].get("head_type", "last") != model.head_type:
        raise ValueError("Checkpoint was trained with a different head; use the matching --head")
    model.head.load_state_dict(state["head"], strict=True)
    return state


def train(args):
    args.run.parent.mkdir(parents=True, exist_ok=True)
    with args.run.with_name(args.run.name + ".lock").open("a") as lock, ExitStack() as resources:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train_locked(args, resources)


def train_locked(args, resources):
    pairs = synthetic_splits(args.synthetic, args.audit, args.smoke)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = new_model(args)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    setup = {
        "experiment": "synthetic_smoke" if args.smoke else "synthetic_course_baseline",
        "data_revision": REVISION, "weights_sha256": model.weights.sha256, "seed": args.seed,
        "audit_sha256": None if args.smoke else sha256(args.audit),
        "batch_size": args.batch_size, "precision": args.precision, "learning_rate": args.lr,
        "split_sizes": {name: len(samples) for name, samples in pairs.items()},
        "torch": str(torch.__version__), "transformers": transformers.__version__,
    }
    if args.backbone != "sat493m" or args.head != "last":
        setup.update(backbone=model.weights.model_id, head_type=args.head)
    if args.color_jitter:
        setup["train_color_jitter"] = {
            "brightness": args.color_jitter, "contrast": args.color_jitter, "saturation": args.color_jitter,
        }
    if args.dice_weight:
        setup["dice_loss_weight"] = args.dice_weight
    if args.weight_decay:
        setup["weight_decay"] = args.weight_decay
    learning_rate = None
    if args.lr_schedule == "cosine":
        setup["lr_schedule"] = {"name": "cosine", "epochs": args.epochs,
                                "warmup_epochs": 0.25, "minimum_lr_ratio": 0.05}
        steps = math.ceil(len(pairs["train"]) / args.batch_size)
        learning_rate = partial(cosine_lr, args.lr, steps, args.epochs)
    checkpoint = args.run / "last.pt"
    history = []
    best = -1.0
    best_head, best_epoch = None, None
    if args.resume:
        state = load_head(model, checkpoint)
        if "initialized_from" in state["setup"]:
            setup["initialized_from"] = state["setup"]["initialized_from"]
        if setup != state["setup"]:
            raise ValueError("Resume parameters differ from the saved run")
        optimizer.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best_mean_dice"]
        best_head, best_epoch = state["best_head"], state["best_epoch"]
        if best_head is not None:
            atomic_checkpoint(args.run / "best.pt", {"head": best_head, "setup": setup, "epoch": best_epoch})
        write_json(args.run / "metrics.json", {"setup": setup, "epochs": history})
    else:
        if args.init_head is not None:
            source = load_head(model, args.init_head)
            setup["initialized_from"] = {
                "checkpoint_sha256": sha256(args.init_head), "source_epoch": source["epoch"],
            }
        args.run.mkdir(parents=True, exist_ok=False)
        write_json(args.run / "config.json", setup)
        atomic_checkpoint(checkpoint, {
            "head": model.head.state_dict(), "epoch": 0, "setup": setup,
            "optimizer": optimizer.state_dict(), "best_mean_dice": best,
            "best_head": best_head, "best_epoch": best_epoch, "history": history,
        })

    writer = None
    if args.tensorboard_logdir:
        from .monitor import add_validation_metrics
        from torch.utils.tensorboard import SummaryWriter

        writer = resources.enter_context(SummaryWriter(str(args.tensorboard_logdir), flush_secs=3))
    for index in range(len(history) + 1, args.epochs + 1):
        training = loader(args.synthetic, pairs["train"], args, shuffle=True, seed=args.seed + index)
        validation = loader(args.synthetic, pairs["val"], args)
        print(f"Epoch {index}/{args.epochs} | {setup['experiment']} | {setup['split_sizes']}", flush=True)
        trained = epoch(model, training, args.device, optimizer, writer, (index - 1) * len(training),
                        dice_weight=args.dice_weight, learning_rate=learning_rate)
        evaluated = epoch(model, validation, args.device,
                          writer=writer, step_offset=(index - 1) * len(validation))
        history.append({"epoch": index, "synthetic_train": trained, "synthetic_validation": evaluated})
        if writer is not None:
            add_validation_metrics(writer, history[-1])
        if evaluated["mean_dice"] > best:
            best = evaluated["mean_dice"]
            best_head = {key: value.detach().cpu().clone() for key, value in model.head.state_dict().items()}
            best_epoch = index
        if index in args.save_epoch:
            atomic_checkpoint(args.run / f"epoch-{index:03d}.pt", {
                "head": model.head.state_dict(), "setup": setup, "epoch": index,
            })
        atomic_checkpoint(checkpoint, {
            "head": model.head.state_dict(), "epoch": index, "setup": setup,
            "optimizer": optimizer.state_dict(), "best_mean_dice": best,
            "best_head": best_head, "best_epoch": best_epoch, "history": history,
        })
        atomic_checkpoint(args.run / "best.pt", {"head": best_head, "setup": setup, "epoch": best_epoch})
        write_json(args.run / "metrics.json", {"setup": setup, "epochs": history})
        print(json.dumps(history[-1]), flush=True)


def evaluate(args):
    pairs = synthetic_splits(args.synthetic, args.audit, args.smoke)
    model = new_model(args)
    state = load_head(model, args.checkpoint)
    metrics = epoch(model, loader(args.synthetic, pairs["val"], args), args.device)
    result = {"split": "synthetic_validation", "subset_only": bool(args.smoke),
              "checkpoint_experiment": state["setup"]["experiment"], "checkpoint_epoch": state["epoch"],
              **metrics}
    write_json(args.output, result)
    print(json.dumps(result), flush=True)
