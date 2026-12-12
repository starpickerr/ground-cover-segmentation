"""Training and evaluation on the original, labeled synthetic splits only."""
import fcntl
import json
import math
import random
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from . import COURSE_EXPERIMENT, INITIALIZATION, MODEL, HRNET, HRNET_DETAIL, DEEPLAB, MODELS
from .boundary import BOUNDARY_WIDTH, boundary_counts, boundary_metrics
from .consistency import view_consistency
from .data import (
    CLASS_NAMES, IGNORE, MANIFEST_SHA, REVISION, SPLIT_COUNTS, SyntheticFiles,
    decode_pair, load_pairs, sha256, source_state, write_json,
)
from .unet import UNet
from .smg import GEOMETRY_WEIGHT, HUBER_BETA, RADIUS, STYLE_ALPHA, STYLE_PROB, geometry_loss


STRONG_COLOR_JITTER = 0.30
STRONG_GAMMA = (0.75, 1.35)
STRESS_PROTOCOL = "horizontal_illumination_ramp_0.55_to_1_alternating"


def photometric_view(rgb, strength, rng, gamma=None):
    image = Image.fromarray(rgb)
    for adjust in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        image = adjust(image).enhance(1 + rng.uniform(-strength, strength))
    if gamma is not None:
        exponent = rng.uniform(*gamma)
        lookup = np.rint((np.arange(256) / 255) ** exponent * 255).astype(np.uint8)
        return lookup[np.asarray(image)]
    return np.array(image)


class SyntheticDataset(Dataset):
    def __init__(self, root, pairs, color_jitter=0.0, seed=0, dual_views=False, stress=False, imaging_aug=False):
        self.files = SyntheticFiles(root)
        self.pairs = pairs
        self.color_jitter = color_jitter
        self.seed = seed
        self.dual_views = dual_views
        self.imaging_aug = imaging_aug
        self.stress = stress

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        rgb, mask = decode_pair(self.files, self.pairs[index])
        if self.stress:
            ramp = np.linspace(0.55, 1.0, rgb.shape[1], dtype=np.float32)
            if index % 2:
                ramp = ramp[::-1]
            rgb = np.rint(rgb * ramp[None, :, None]).astype(np.uint8)
        # Each view is independent of worker count and reproducible across resumed epochs.
        weak = photometric_view(rgb, self.color_jitter, random.Random(f"{self.seed}:{index}")) \
            if self.color_jitter else rgb
        views = [weak]
        if self.dual_views:
            views.append(photometric_view(rgb, STRONG_COLOR_JITTER,
                                          random.Random(f"{self.seed}:{index}:strong"), STRONG_GAMMA))
        if self.imaging_aug:
            rng = random.Random(f"{self.seed}:{index}:imaging")
            image = Image.fromarray(views[-1])
            scale = rng.uniform(0.55, 1.0)
            small = tuple(max(1, round(n * scale)) for n in image.size)
            image = image.resize(small, Image.Resampling.BOX).resize(image.size, Image.Resampling.BILINEAR)
            gains = np.array([rng.uniform(0.85, 1.15) for _ in range(3)], dtype=np.float32)
            views[-1] = np.clip(np.asarray(image) * gains, 0, 255).astype(np.uint8)
        return torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2), torch.from_numpy(mask)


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


def loader(root, pairs, args, shuffle=False, seed=0, stress=False):
    color_jitter = args.color_jitter if shuffle else 0.0
    return DataLoader(
        SyntheticDataset(root, pairs, color_jitter, seed, dual_views=shuffle and args.dual_views, stress=stress,
                         imaging_aug=shuffle and getattr(args, "imaging_aug", False)),
        batch_size=args.batch_size,
        shuffle=shuffle, generator=torch.Generator().manual_seed(seed),
        num_workers=args.workers, pin_memory=args.device.startswith("cuda"),
    )


def new_model(args, components=""):
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; choose --device cpu or fix the CUDA environment")
    if args.precision == "bf16" and (
        not args.device.startswith("cuda") or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("bf16 here requires a CUDA device with native bf16; use --precision fp32")
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU via CUDA_VISIBLE_DEVICES")
    if getattr(args, "architecture", MODEL) == DEEPLAB:
        if components:
            raise ValueError("U-Net components do not apply to DeepLab")
        from .deeplab import DeepLabPlus
        return DeepLabPlus(args.device, args.precision)
    if getattr(args, "architecture", MODEL) in (HRNET, HRNET_DETAIL):
        if components:
            raise ValueError("U-Net components do not apply to HRNet")
        from .hrnet import HRNetSegmentation
        return HRNetSegmentation(args.device, args.precision, args.architecture == HRNET_DETAIL)
    return UNet(args.device, args.precision, components)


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
          dice_weight=0.0, learning_rate=None, consistency_weight=0.0, consistency_mode="none", seed=0):
    training = optimizer is not None
    model.train(training)
    num_classes = len(CLASS_NAMES)
    n_valid = 0
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    total_dice = torch.zeros_like(total_loss) if dice_weight else None
    total_consistency = torch.zeros_like(total_loss) if consistency_weight else None
    consistency_support = torch.zeros((), device=device, dtype=torch.int64) if consistency_weight else None
    with_geometry = training and model.geometry_head is not None
    total_geometry = torch.zeros_like(total_loss)
    geometry_support = torch.zeros((), device=device, dtype=torch.int64)
    # Rows are ground truth, columns are prediction.
    conf = torch.zeros((num_classes, num_classes), device=device, dtype=torch.int64)
    boundaries = None if training else torch.zeros((2, num_classes), device=device, dtype=torch.int64)
    class_ids = torch.arange(num_classes, device=device).view(1, -1, 1, 1)
    started = time.monotonic()
    with torch.set_grad_enabled(training):
        for step, (views, mask) in enumerate(batches, start=1):
            valid = int(torch.count_nonzero(mask != IGNORE))
            if not valid:
                continue
            batch_size, view_count = views.shape[:2]
            rgb = views.flatten(0, 1).to(device, non_blocking=True)
            target = mask.to(device, dtype=torch.long, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(rgb, views=view_count, style_seed=f"{seed}:{step_offset + step}", geometry=with_geometry)
            if with_geometry:
                output, distances = output
            logits = output.unflatten(0, (batch_size, view_count)).unbind(dim=1)
            loss = sum(F.cross_entropy(view, target, ignore_index=IGNORE, reduction="sum")
                       for view in logits) / view_count
            if training:
                if learning_rate is not None:
                    for group in optimizer.param_groups:
                        group["lr"] = learning_rate(step_offset + step - 1)
                objective = loss / valid
                if dice_weight:
                    dice_loss = sum(soft_dice_loss(view, target, class_ids) for view in logits) / view_count
                    objective = objective + dice_weight * dice_loss
                    total_dice += dice_loss.detach().double() * valid
                if consistency_weight:
                    js, support = view_consistency(*logits, target, consistency_mode)
                    objective = objective + consistency_weight * js
                    total_consistency += js.detach().double() * valid
                    consistency_support += support
                if with_geometry:
                    geo, count = geometry_loss(distances, target, view_count)
                    objective = objective + GEOMETRY_WEIGHT * geo
                    total_geometry += geo.detach().double() * valid
                    geometry_support += count.to(torch.int64)
                objective.backward()
                optimizer.step()
            with torch.no_grad():
                pred = logits[0].argmax(1, keepdim=True)
                gt = target.unsqueeze(1) == class_ids
                for label in range(num_classes):
                    conf[label] += ((pred == class_ids) & gt[:, label:label + 1]).sum((0, 2, 3))
                if boundaries is not None:
                    boundaries += boundary_counts(pred, target, class_ids)
            total_loss += loss.detach().double()
            n_valid += valid
            if step % 100 == 0 or (training and step == 1 and model.components):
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
    if total_consistency is not None:
        metrics["consistency_loss"] = float(total_consistency) / n_valid
        metrics["consistency_support"] = int(consistency_support)
    if with_geometry:
        metrics["geometry_loss"] = float(total_geometry) / n_valid
        metrics["geometry_support_pixels"] = int(geometry_support)
    metrics["objective"] = (metrics["cross_entropy"] + dice_weight * metrics.get("soft_dice_loss", 0)
                            + consistency_weight * metrics.get("consistency_loss", 0)
                            + GEOMETRY_WEIGHT * metrics.get("geometry_loss", 0))
    if learning_rate is not None:
        metrics["last_learning_rate"] = optimizer.param_groups[0]["lr"]
    metrics.update(dice(conf.cpu()))
    if boundaries is not None:
        metrics.update(boundary_metrics(boundaries.cpu()))
    return metrics


def dice(confusion):
    intersection = confusion.diag()
    counts = confusion.sum(0) + confusion.sum(1)
    scores = [2 * int(hit) / int(total) if total else None for hit, total in zip(intersection, counts)]
    defined = [score for score in scores if score is not None]
    return {
        "mean_dice": sum(defined) / len(defined) if defined else None,
        "pixel_accuracy": int(intersection.sum()) / int(confusion.sum()) if defined else None,
        "dice_by_class": dict(zip(CLASS_NAMES, scores)),
        "confusion_matrix": confusion.tolist(),
    }


def atomic_checkpoint(path, payload):
    part = path.with_name(path.name + ".part")
    torch.save(payload, part)
    part.replace(path)


def read_checkpoint(checkpoint):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    setup = state.get("setup", {})
    if setup.get("model") not in MODELS or setup.get("initialization") != INITIALIZATION or "model" not in state:
        raise ValueError("Only randomly initialized course checkpoints are supported")
    return state


def evaluation_model(args):
    state = read_checkpoint(args.checkpoint)
    args.architecture = state["setup"]["model"]
    model = new_model(args, state["setup"].get("components", ""))
    model.load_state_dict(state["model"], strict=True)
    return model.eval(), state


def load_checkpoint(model, checkpoint, expected):
    state = read_checkpoint(checkpoint)
    if state["setup"] != expected:
        raise ValueError("Resume parameters differ from the saved run")
    model.load_state_dict(state["model"], strict=True)
    return state


def train(args):
    args.run.parent.mkdir(parents=True, exist_ok=True)
    with args.run.with_name(args.run.name + ".lock").open("a") as lock, ExitStack() as resources:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train_locked(args, resources)


def extend(args):
    """Keep the original run read-only; recover all scientific settings from its last checkpoint."""
    parent, child = args.from_run.resolve(), args.run.resolve()
    if child == parent or parent in child.parents or child in parent.parents:
        raise ValueError("Parent and extension must be separate, non-nested directories")
    args.from_run, args.run = parent, child
    checkpoint = parent / "last.pt"
    state = read_checkpoint(checkpoint)
    original = state["setup"]
    if original != json.loads((parent / "config.json").read_text()):
        raise ValueError("Parent config.json does not match last.pt")
    completed = state["epoch"]
    if (original["experiment"] != COURSE_EXPERIMENT or completed != original["epochs"]
            or completed < 1 or args.epochs <= completed or "continuation" in original):
        raise ValueError("Expected a completed original course run and a larger total epoch target")
    if ([e["epoch"] for e in state.get("history", [])] != list(range(1, completed + 1))
            or not state.get("best_model") or not state.get("optimizer", {}).get("state")
            or len(state["optimizer"]["param_groups"]) != 1):
        raise ValueError("Parent lacks the complete epoch history, best model, or AdamW state")

    args.parent_state = state
    args.parent_sha256 = sha256(checkpoint)
    args.seed = original["seed"]
    args.architecture = original["model"]
    args.imaging_aug = bool(original.get("imaging_augmentation"))
    args.components = original.get("components", "")
    args.precision = original["precision"]
    args.batch_size = original["batch_size"]
    args.lr = original["learning_rate"]
    args.lr_schedule = original.get("lr_schedule", {}).get("name", "constant")
    args.weight_decay = original.get("weight_decay", 0.0)
    args.dice_weight = original.get("dice_loss_weight", 0.0)
    args.color_jitter = original.get("train_color_jitter", {}).get("brightness", 0.0)
    args.dual_views = original["views_per_image"] == 2
    args.consistency_mode = original["consistency_mode"]
    args.consistency_weight = original["consistency_weight"]
    args.smoke, args.tensorboard_logdir, args.save_epoch = None, None, []
    train(args)


def training_audit_sha(args):
    """Keep the original audited run identity when resuming an exact dataset copy."""
    if args.smoke:
        return None
    local_sha = sha256(args.audit)
    parent = getattr(args, "from_run", None)
    origin = (parent or args.run) / "origin_audit.json"
    if (not args.resume and not parent) or not origin.exists() or sha256(origin) == local_sha:
        return local_sha

    # synthetic_splits has already checked the live root, file state and split sizes.
    original = json.loads(origin.read_text())
    current = json.loads(args.audit.read_text())
    for report in (original, current):
        del report["root"], report["source_state_sha256"]
    if current != original:
        raise ValueError("Destination audit does not reproduce the original dataset report")
    sums = args.synthetic / "SHA256SUMS"
    if sha256(sums) != "25388177033adc02aad72106b73088d4e4f7172724ca63ac41e543561c6953ee":
        raise ValueError("Dataset checksum list differs from the pinned release")
    for line in sums.read_text().splitlines():
        expected, name = line.split()
        if sha256(args.synthetic / name) != expected:
            raise ValueError(f"Dataset content differs at {name}")
    # load_checkpoint still compares this digest and *all* training settings.
    return sha256(origin)


def train_locked(args, resources):
    pairs = synthetic_splits(args.synthetic, args.audit, args.smoke)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = new_model(args, args.components)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    parent = getattr(args, "parent_state", None)
    original_epochs = parent["epoch"] if parent else args.epochs
    setup = {
        "experiment": "scratch_smoke" if args.smoke else COURSE_EXPERIMENT,
        "model": getattr(args, "architecture", MODEL), "initialization": INITIALIZATION,
        "data_revision": REVISION, "seed": args.seed,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "audit_sha256": training_audit_sha(args),
        "batch_size": args.batch_size, "precision": args.precision, "learning_rate": args.lr,
        "epochs": original_epochs, "views_per_image": 2 if args.dual_views else 1,
        "consistency_mode": args.consistency_mode, "consistency_weight": args.consistency_weight,
        "boundary_width_pixels": BOUNDARY_WIDTH,
        "split_sizes": {name: len(samples) for name, samples in pairs.items()},
        "torch": str(torch.__version__),
    }
    if args.components:
        setup["components"] = args.components
        if "s" in args.components:
            setup["mixstyle"] = {"encoder_block": 1, "probability": STYLE_PROB, "beta_alpha": STYLE_ALPHA}
        if "g" in args.components:
            setup["geometry"] = {"distance": "chessboard", "radius": RADIUS, "ignore_margin": RADIUS + 1,
                                 "weight": GEOMETRY_WEIGHT, "huber_beta": HUBER_BETA}
    if getattr(args, "imaging_aug", False):
        setup["imaging_augmentation"] = {"scale": [0.55, 1.0], "rgb_gain": [0.85, 1.15], "view": "last"}
    if args.color_jitter:
        setup["train_color_jitter"] = {
            "brightness": args.color_jitter, "contrast": args.color_jitter, "saturation": args.color_jitter,
        }
    if args.dice_weight:
        setup["dice_loss_weight"] = args.dice_weight
    if args.dual_views:
        setup["strong_view"] = {"color_jitter": STRONG_COLOR_JITTER, "gamma": list(STRONG_GAMMA)}
    if args.weight_decay:
        setup["weight_decay"] = args.weight_decay
    learning_rate = None
    if args.lr_schedule == "cosine":
        setup["lr_schedule"] = {"name": "cosine", "epochs": original_epochs,
                                "warmup_epochs": 0.25, "minimum_lr_ratio": 0.05}
        steps = math.ceil(len(pairs["train"]) / args.batch_size)
        learning_rate = partial(cosine_lr, args.lr, steps, original_epochs)
    if parent:
        if setup != parent["setup"]:
            raise ValueError("Current code, environment or dataset does not reproduce the parent setup")
        # The original schedule ended. Keep the final AdamW learning rate, without a restart.
        tail_lr = parent["optimizer"]["param_groups"][0]["lr"]
        setup = {**setup, "epochs": args.epochs, "continuation": {
            "parent_last_sha256": args.parent_sha256, "parent_epoch": original_epochs,
            "lr_policy": "constant_at_parent_final_lr", "learning_rate": tail_lr,
        }}
        learning_rate = lambda step: tail_lr

        if not args.resume:
            if args.run.exists():
                raise FileExistsError(f"Extension already exists: {args.run}; use --resume to continue it")
            # Publish the entire starting state at once; a failed preparation never shadows the parent.
            with TemporaryDirectory(dir=args.run.parent) as temporary:
                staging = Path(temporary) / "run"
                staging.mkdir()
                write_json(staging / "config.json", setup)
                atomic_checkpoint(staging / "last.pt", {**parent, "setup": setup})
                staging.rename(args.run)
    checkpoint = args.run / "last.pt"
    history = []
    best = -1.0
    best_model, best_epoch = None, None
    if args.resume or parent:
        state = load_checkpoint(model, checkpoint, expected=setup)
        optimizer.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best_mean_dice"]
        best_model, best_epoch = state["best_model"], state["best_epoch"]
        if best_model is not None:
            atomic_checkpoint(args.run / "best.pt", {"model": best_model, "setup": setup, "epoch": best_epoch})
        write_json(args.run / "metrics.json", {"setup": setup, "epochs": history})
    else:
        args.run.mkdir(parents=True, exist_ok=False)
        write_json(args.run / "config.json", setup)
        atomic_checkpoint(checkpoint, {
            "model": model.state_dict(), "epoch": 0, "setup": setup,
            "optimizer": optimizer.state_dict(), "best_mean_dice": best,
            "best_model": best_model, "best_epoch": best_epoch, "history": history,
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
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        trained = epoch(model, training, args.device, optimizer, writer, (index - 1) * len(training),
                        dice_weight=args.dice_weight, learning_rate=learning_rate,
                        consistency_weight=args.consistency_weight, consistency_mode=args.consistency_mode, seed=args.seed)
        if args.device == "cuda":
            trained["peak_allocated_gpu_mib"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
        evaluated = epoch(model, validation, args.device,
                          writer=writer, step_offset=(index - 1) * len(validation))
        history.append({"epoch": index, "synthetic_train": trained, "synthetic_validation": evaluated})
        if writer is not None:
            add_validation_metrics(writer, history[-1])
        improved = evaluated["mean_dice"] > best
        if improved:
            best = evaluated["mean_dice"]
            best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = index
        if index in args.save_epoch:
            atomic_checkpoint(args.run / f"epoch-{index:03d}.pt", {
                "model": model.state_dict(), "setup": setup, "epoch": index,
            })
        atomic_checkpoint(checkpoint, {
            "model": model.state_dict(), "epoch": index, "setup": setup,
            "optimizer": optimizer.state_dict(), "best_mean_dice": best,
            "best_model": best_model, "best_epoch": best_epoch, "history": history,
        })
        if improved:
            atomic_checkpoint(args.run / "best.pt", {"model": best_model, "setup": setup, "epoch": best_epoch})
        write_json(args.run / "metrics.json", {"setup": setup, "epochs": history})
        print(json.dumps(history[-1]), flush=True)


def evaluate(args):
    pairs = synthetic_splits(args.synthetic, args.audit, args.smoke)
    model, state = evaluation_model(args)
    metrics = epoch(model, loader(args.synthetic, pairs["val"], args, stress=args.stress), args.device)
    result = {"split": "synthetic_validation", "subset_only": bool(args.smoke),
              "protocol": STRESS_PROTOCOL if args.stress else "clean",
              "checkpoint_experiment": state["setup"]["experiment"], "checkpoint_epoch": state["epoch"],
              **metrics}
    write_json(args.output, result)
    print(json.dumps(result), flush=True)
