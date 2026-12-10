"""Train-only appearance perturbation and mask-derived geometry supervision."""
import random

import torch
from torch.nn import functional as F

from .data import IGNORE

RADIUS = 8
GEOMETRY_WEIGHT = 0.1
HUBER_BETA = 0.1
STYLE_PROB = 0.5
STYLE_ALPHA = 0.1


def mix_style(features, views, seed):
    images = features.size(0) // views
    rng = random.Random(seed)
    if images < 2 or rng.random() >= STYLE_PROB:
        return features
    # Pair different source images; a weak view never borrows its own strong view.
    offset = rng.randrange(1, images) * views
    mix = features.new_tensor([rng.betavariate(STYLE_ALPHA, STYLE_ALPHA) for _ in range(images)])
    mix = mix.repeat_interleave(views).view(-1, 1, 1, 1).float()
    variance, mean = torch.var_mean(features.detach().float(), dim=(2, 3), unbiased=False, keepdim=True)
    std = (variance + 1e-6).sqrt()
    scale = torch.lerp(std.roll(offset, 0), std, mix) / std
    shift = torch.lerp(mean.roll(offset, 0), mean, mix) - scale * mean
    return torch.addcmul(shift.to(features.dtype), features, scale.to(features.dtype))


def distance_target(mask):
    """Chessboard distance to both endpoints of known 4-neighbor label changes."""
    known = mask != IGNORE
    horizontal = known[:, :, 1:] & known[:, :, :-1] & (mask[:, :, 1:] != mask[:, :, :-1])
    vertical = known[:, 1:] & known[:, :-1] & (mask[:, 1:] != mask[:, :-1])
    edges = torch.zeros_like(known)
    edges[:, :, 1:] |= horizontal
    edges[:, :, :-1] |= horizontal
    edges[:, 1:] |= vertical
    edges[:, :-1] |= vertical
    bands = torch.stack((edges, ~known), dim=1).float()
    distance = torch.zeros_like(bands[:, :1])
    for _ in range(RADIUS):
        distance += 1 - bands[:, :1]
        bands = F.max_pool2d(bands, 3, stride=1, padding=1)
    # An unknown pixel could conceal a transition at its first known neighbor.
    unsafe = F.max_pool2d(bands[:, 1:], 3, stride=1, padding=1)
    return distance / RADIUS, 1 - unsafe


def geometry_loss(raw, mask, views):
    target, support = distance_target(mask)
    predictions = raw.float().sigmoid().reshape(mask.size(0), views, *mask.shape[-2:])
    errors = F.smooth_l1_loss(predictions, target.expand_as(predictions), beta=HUBER_BETA, reduction="none")
    count = support.sum()
    return (errors * support).sum() / (count * views).clamp_min(1), count
