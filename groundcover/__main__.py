import argparse
from pathlib import Path

from . import INITIALIZATION, MODEL, MODELS, ROOT
from .data import SIZE, audit, write_json


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def nonnegative(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return result


def model_options(parser):
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")


def synthetic_options(parser):
    parser.add_argument("--synthetic", type=Path, default=ROOT / "data/synthetic")
    parser.add_argument("--audit", type=Path, default=ROOT / "data/synthetic_audit.json")
    parser.add_argument("--smoke", type=positive, metavar="PAIRS_PER_SPLIT",
                        help="Use only the first N pairs of part 000 in each split (not a full baseline)")
    parser.add_argument("--batch-size", type=positive, default=8)
    parser.add_argument("--workers", type=nonnegative, default=4)


def verify_model(args):
    import torch

    from .train import new_model

    model = new_model(args).eval()
    with torch.inference_mode():
        rgb = torch.linspace(0, 255, 3 * SIZE * SIZE, device=args.device).to(torch.uint8)
        rgb = rgb.view(1, 3, SIZE, SIZE)
        logits = model(rgb)
        if logits.shape != (1, 4, SIZE, SIZE) or not torch.isfinite(logits).all():
            raise ValueError("Expected finite four-class logits at the input resolution")
    result = {
        "model": args.architecture, "initialization": INITIALIZATION,
        "device": args.device,
        "device_name": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "precision": args.precision,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "segmentation_logits_shape": list(logits.shape), "finite": True,
    }
    write_json(args.output or ROOT / "runs/scratch/model_verification.json", result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Four-class segmentation with U-Net trained from scratch")
    commands = parser.add_subparsers(dest="command", required=True)
    audit_parser = commands.add_parser("audit", help="verify every official synthetic pair and count pixels")
    audit_parser.add_argument("--synthetic", type=Path, default=ROOT / "data/synthetic")
    audit_parser.add_argument("--output", type=Path, default=ROOT / "data/synthetic_audit.json")
    audit_parser.add_argument("--workers", type=positive, default=4)

    verify_parser = commands.add_parser("verify-model", help="initialize a segmentation model and verify a finite 512×512 forward")
    model_options(verify_parser)
    verify_parser.add_argument("--architecture", choices=MODELS, default=MODEL)
    verify_parser.add_argument("--output", type=Path)

    train_parser = commands.add_parser("train")
    model_options(train_parser)
    train_parser.add_argument("--architecture", choices=MODELS, default=MODEL)
    synthetic_options(train_parser)
    train_parser.add_argument("--imaging-aug", action="store_true")
    train_parser.add_argument("--components", choices=("s", "m", "g", "sm", "sg", "mg", "smg"), default="")
    train_parser.add_argument("--run", type=Path, required=True)
    train_parser.add_argument("--epochs", type=positive, default=1)
    train_parser.add_argument("--save-epoch", type=positive, action="append", default=[],
                              help="Keep a separate evaluation checkpoint at this epoch (repeatable)")
    train_parser.add_argument("--lr", type=float, default=0.001)
    train_parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant",
                              help="Cosine schedule uses quarter-epoch warmup and decays to 5% of peak LR")
    train_parser.add_argument("--weight-decay", type=float, default=0.0)
    train_parser.add_argument("--dice-weight", type=float, default=0.0,
                              help="Weight of masked soft Dice added to cross-entropy")
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--color-jitter", type=float, default=0.0, metavar="STRENGTH",
                              help="Randomize training RGB brightness, contrast and saturation; 0 disables it")
    train_parser.add_argument("--dual-views", action="store_true", help="Train on paired weak/strong RGB views")
    train_parser.add_argument("--consistency-mode", choices=("none", "pixel", "boundary-pixel", "boundary-margin"),
                              default="none")
    train_parser.add_argument("--consistency-weight", type=float, default=0.0,
                              help="Weight of masked Jensen–Shannon loss in a dual-view run")
    train_parser.add_argument("--resume", action="store_true", help="Restore this scratch run from RUN/last.pt")
    train_parser.add_argument("--tensorboard-logdir", type=Path, help="write live TensorBoard scalars")

    extend_parser = commands.add_parser("extend", help="extend a completed course run in a separate directory")
    extend_parser.add_argument("--from-run", type=Path, required=True, help="read-only parent containing last.pt and config.json")
    extend_parser.add_argument("--run", type=Path, required=True, help="new run directory, separate from the parent")
    extend_parser.add_argument("--epochs", type=positive, required=True, help="target total epochs, including the parent history")
    extend_parser.add_argument("--resume", action="store_true", help="resume this extension instead of creating it")
    extend_parser.add_argument("--synthetic", type=Path, default=ROOT / "data/synthetic")
    extend_parser.add_argument("--audit", type=Path, default=ROOT / "data/synthetic_audit.json")
    extend_parser.add_argument("--workers", type=nonnegative, default=6)
    extend_parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))

    eval_parser = commands.add_parser("evaluate", help="score the labeled synthetic validation split")
    model_options(eval_parser)
    synthetic_options(eval_parser)
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument("--output", type=Path, required=True)
    eval_parser.add_argument("--stress", action="store_true", help="Evaluate a fixed illumination ramp on synthetic validation")

    kaggle_parser = commands.add_parser("prepare-kaggle", help="stage only the official real image splits")
    kaggle_parser.add_argument("--archive", type=Path, required=True)
    kaggle_parser.add_argument("--output", type=Path, required=True)

    infer_parser = commands.add_parser("infer", help="produce masks without using real images for training")
    model_options(infer_parser)
    infer_parser.add_argument("--split", choices=("real_val", "real_test"), required=True)
    infer_parser.add_argument("--images", type=Path, required=True)
    infer_parser.add_argument("--checkpoint", type=Path, required=True)
    infer_parser.add_argument("--sample-submission", type=Path, help="official or prepared CSV template")
    infer_parser.add_argument("--output", type=Path, required=True)
    infer_parser.add_argument("--previews", type=nonnegative, default=16)
    infer_parser.add_argument("--tta", choices=("none", "hflip"), default="none",
                              help="Average original and realigned horizontal-flip logits")
    infer_parser.add_argument("--rle-order", choices=("C", "F"), default="C",
                              help="C follows the starter and observed scorer; F reproduces earlier runs")

    reencode_parser = commands.add_parser("reencode", help="make a new CSV from saved real_test masks")
    reencode_parser.add_argument("--source", type=Path, required=True)
    reencode_parser.add_argument("--sample-submission", type=Path, required=True)
    reencode_parser.add_argument("--rle-order", choices=("C", "F"), required=True)
    reencode_parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "audit":
        audit(args.synthetic, args.output, args.workers)
        print(f"Full audit saved to {args.output}", flush=True)
    elif args.command == "verify-model":
        verify_model(args)
    elif args.command == "prepare-kaggle":
        from .official import prepare_kaggle

        prepare_kaggle(args)
    elif args.command == "infer":
        from .inference import infer

        if bool(args.sample_submission) != (args.split == "real_test"):
            parser.error("--sample-submission is required only for real_test")
        infer(args)
    elif args.command == "reencode":
        from .inference import reencode

        reencode(args)
    elif args.command == "extend":
        from .train import extend

        extend(args)
    else:
        from .train import evaluate, train

        if args.command == "train":
            if not 0 < args.lr < float("inf"):
                parser.error("--lr must be positive and finite")
            if not 0 <= args.color_jitter <= 1:
                parser.error("--color-jitter must be between 0 and 1")
            if not 0 <= args.weight_decay < float("inf"):
                parser.error("--weight-decay must be nonnegative and finite")
            if not 0 <= args.dice_weight < float("inf"):
                parser.error("--dice-weight must be nonnegative and finite")
            if not 0 <= args.consistency_weight < float("inf"):
                parser.error("--consistency-weight must be nonnegative and finite")
            if args.consistency_weight and not args.dual_views:
                parser.error("--consistency-weight requires --dual-views")
            if bool(args.consistency_weight) != (args.consistency_mode != "none"):
                parser.error("Use a positive --consistency-weight exactly when --consistency-mode is active")
            if any(index > args.epochs for index in args.save_epoch):
                parser.error("--save-epoch cannot exceed --epochs")
            train(args)
        else:
            evaluate(args)


if __name__ == "__main__":
    main()
