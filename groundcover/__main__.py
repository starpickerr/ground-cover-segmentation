import argparse
from pathlib import Path

from . import ROOT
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
    parser.add_argument("--backbone", choices=("sat493m", "lvd1689m"), default="sat493m")
    parser.add_argument("--head",
                        choices=("last", "multilayer", "multilayer-conv",
                                 "multilayer-gated", "multilayer-additive"),
                        default="last")
    parser.add_argument("--model-dir", type=Path, help="Local model directory; defaults to the selected backbone cache")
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

    from .model import WEIGHT_SIZE
    from .train import new_model

    model = new_model(args)
    weights = model.weights
    with torch.inference_mode():
        rgb = torch.linspace(0, 255, 3 * SIZE * SIZE, device=args.device).to(torch.uint8)
        rgb = rgb.view(1, 3, SIZE, SIZE)
        normalized = (rgb.float() / 255 - model.mean) / model.std
        tokens = model.backbone(pixel_values=normalized.to(model.backbone.dtype)).last_hidden_state
        logits = model(rgb)
        if (tokens.shape != (1, 1029, 1024) or logits.shape != (1, 4, SIZE, SIZE)
                or not torch.isfinite(tokens).all() or not torch.isfinite(logits).all()):
            raise ValueError(f"Unexpected shapes or non-finite values in {weights.pretraining} forward")
    result = {
        "model_id": weights.model_id, "pretraining": weights.pretraining, "head": args.head,
        "device": args.device,
        "device_name": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "precision": args.precision, "weights_bytes": WEIGHT_SIZE, "weights_sha256": weights.sha256,
        "modelscope_revision": weights.modelscope_revision, "modelscope_weights_revision": weights.file_revision,
        "upstream_hugging_face_revision": weights.hf_revision,
        "upstream_lfs_pointer_git_oid": weights.hf_pointer_oid,
        "model_dir": str(args.model_dir.resolve()), "license": "DINOv3 License (August 19, 2025)",
        "backbone_parameters": sum(p.numel() for p in model.backbone.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "token_shape": list(tokens.shape), "segmentation_logits_shape": list(logits.shape), "finite": True,
    }
    filename = "model_verification.json" if (args.backbone, args.head) == ("sat493m", "last") else (
        f"model_verification_{args.backbone}_{args.head}.json")
    write_json(args.output or ROOT / "runs" / filename, result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Four-class segmentation with a frozen DINOv3 ViT-L/16")
    commands = parser.add_subparsers(dest="command", required=True)
    audit_parser = commands.add_parser("audit", help="verify every official synthetic pair and count pixels")
    audit_parser.add_argument("--synthetic", type=Path, default=ROOT / "data/synthetic")
    audit_parser.add_argument("--output", type=Path, default=ROOT / "data/synthetic_audit.json")
    audit_parser.add_argument("--workers", type=positive, default=4)

    verify_parser = commands.add_parser("verify-model", help="verify hashes and run a 512×512 forward")
    model_options(verify_parser)
    verify_parser.add_argument("--output", type=Path)

    train_parser = commands.add_parser("train")
    model_options(train_parser)
    synthetic_options(train_parser)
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
    continuation = train_parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", action="store_true", help="Restore the full state from RUN/last.pt")
    continuation.add_argument("--init-head", type=Path,
                              help="Start a new run from a trained head without restoring the optimizer")
    train_parser.add_argument("--tensorboard-logdir", type=Path, help="write live TensorBoard scalars")

    eval_parser = commands.add_parser("evaluate", help="score the labeled synthetic validation split")
    model_options(eval_parser)
    synthetic_options(eval_parser)
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument("--output", type=Path, required=True)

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
    if args.command in ("verify-model", "train", "evaluate", "infer") and args.model_dir is None:
        args.model_dir = ROOT / "models" / f"dinov3-vitl16-pretrain-{args.backbone}"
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
            if any(index > args.epochs for index in args.save_epoch):
                parser.error("--save-epoch cannot exceed --epochs")
            train(args)
        else:
            evaluate(args)


if __name__ == "__main__":
    main()
