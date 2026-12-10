"""Cross-view agreement for pixels or the class margins across labeled boundaries."""
import math

import torch
from torch.nn import functional as F

from .data import IGNORE

CONSISTENCY_MODES = ("none", "pixel", "boundary-pixel", "boundary-margin")


def jensen_shannon(log_p, log_q):
    log_mix = torch.logaddexp(log_p, log_q) - math.log(2)
    return ((log_p.exp() * (log_p - log_mix) + log_q.exp() * (log_q - log_mix)) / 2).sum(1)


def boundary_pairs(target):
    """Yield every rightward and downward cross-class edge once, excluding Ignore."""
    valid = target != IGNORE
    horizontal = (target[:, :, :-1] != target[:, :, 1:]) & valid[:, :, :-1] & valid[:, :, 1:]
    vertical = (target[:, :-1, :] != target[:, 1:, :]) & valid[:, :-1, :] & valid[:, 1:, :]
    batch, row, col = horizontal.nonzero(as_tuple=True)
    yield (batch, row, col), (batch, row, col + 1)
    batch, row, col = vertical.nonzero(as_tuple=True)
    yield (batch, row, col), (batch, row + 1, col)


def relative_margin(logits, first, second, label_a, label_b):
    """Change in the a-vs-b logit margin across an oriented pixel pair."""
    logits = logits.permute(0, 2, 3, 1)
    return ((logits[first + (label_a,)] - logits[first + (label_b,)])
            - (logits[second + (label_a,)] - logits[second + (label_b,)]))


def view_consistency(weak, strong, target, mode):
    """Return the normalized loss and its support (pixels or boundary pairs)."""
    if mode not in CONSISTENCY_MODES[1:]:
        raise ValueError(f"Not an active consistency mode: {mode}")
    if mode in ("pixel", "boundary-pixel"):
        pixel = jensen_shannon(weak.log_softmax(1), strong.log_softmax(1))
        if mode == "pixel":
            valid = target != IGNORE
            support = valid.sum()
            return pixel.masked_fill(~valid, 0).sum() / support.clamp_min(1), support

    terms = []
    for first, second in boundary_pairs(target):
        if mode == "boundary-pixel":
            terms.append((pixel[first] + pixel[second]) / 2)
        else:
            label_a, label_b = target[first], target[second]
            weak_margin = relative_margin(weak, first, second, label_a, label_b)
            strong_margin = relative_margin(strong, first, second, label_a, label_b)
            # Two endpoints form one margin; divide by two to use the mean signed evidence.
            log_p = F.logsigmoid(torch.stack((weak_margin, -weak_margin), 1) / 2)
            log_q = F.logsigmoid(torch.stack((strong_margin, -strong_margin), 1) / 2)
            terms.append(jensen_shannon(log_p, log_q))
    terms = torch.cat(terms)
    return terms.sum() / max(terms.numel(), 1), terms.numel()
