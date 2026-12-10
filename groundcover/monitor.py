"""Write epoch metrics to TensorBoard."""


def add_validation_metrics(writer, record):
    epoch = record["epoch"]
    validation = record["synthetic_validation"]
    writer.add_scalar("synthetic_validation/mean_dice", validation["mean_dice"], epoch)
    if validation.get("mean_boundary_iou") is not None:
        writer.add_scalar("synthetic_validation/mean_boundary_iou", validation["mean_boundary_iou"], epoch)
    for split in ("synthetic_train", "synthetic_validation"):
        for key in ("cross_entropy", "soft_dice_loss", "consistency_loss", "objective", "pixel_accuracy"):
            if key in record[split]:
                writer.add_scalar(f"{split}/{key}", record[split][key], epoch)
    for name, score in validation["dice_by_class"].items():
        if score is not None:
            writer.add_scalar(f"synthetic_validation/dice_{name.lower()}", score, epoch)
