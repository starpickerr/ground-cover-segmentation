"""Boundary IoU on labeled synthetic validation images."""
import torch
from torch.nn import functional as F

from .data import CLASS_NAMES, IGNORE

BOUNDARY_WIDTH = 2


def _near(mask):
    return F.max_pool2d(mask.float(), 2 * BOUNDARY_WIDTH + 1,
                        stride=1, padding=BOUNDARY_WIDTH).bool()


def boundary_counts(predicted, target, class_ids):
    target = target.unsqueeze(1)
    known = ~_near(target == IGNORE)
    pred_mask = predicted == class_ids
    true_mask = target == class_ids
    pred_boundary = pred_mask & _near(~pred_mask) & known
    true_boundary = true_mask & _near(~true_mask) & known
    axes = (0, 2, 3)
    return torch.stack(((pred_boundary & true_boundary).sum(axes),
                        (pred_boundary | true_boundary).sum(axes)))


def boundary_metrics(counts):
    scores = [int(hit) / int(total) if total else None for hit, total in zip(*counts)]
    defined = [score for score in scores if score is not None]
    return {
        "boundary_width_pixels": BOUNDARY_WIDTH,
        "mean_boundary_iou": sum(defined) / len(defined) if defined else None,
        "boundary_iou_by_class": dict(zip(CLASS_NAMES, scores)),
    }
