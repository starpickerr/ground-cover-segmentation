import unittest

import torch

from groundcover.boundary import boundary_counts, boundary_metrics
from groundcover.consistency import boundary_pairs, jensen_shannon, relative_margin, view_consistency


class BoundaryStudyTest(unittest.TestCase):
    def test_pairs_are_unique_cross_class_edges_and_exclude_ignore(self):
        target = torch.tensor([[[0, 1, 255], [2, 1, 3]]])
        pairs = set()
        for first, second in boundary_pairs(target):
            pairs.update(zip(zip(*(axis.tolist() for axis in first)),
                             zip(*(axis.tolist() for axis in second))))
        self.assertEqual(pairs, {
            ((0, 0, 0), (0, 0, 1)),
            ((0, 0, 0), (0, 1, 0)),
            ((0, 1, 0), (0, 1, 1)),
            ((0, 1, 1), (0, 1, 2)),
        })

    def test_margin_cancels_shared_class_bias_but_pixel_loss_does_not(self):
        target = torch.tensor([[[0, 1]]])
        weak = torch.tensor([[[[2., -1.]], [[-1., 1.]], [[0., 0.]], [[0., 0.]]]])
        strong = weak + torch.tensor([1., -0.5, 0.1, 0.]).view(1, 4, 1, 1)
        first, second = next(boundary_pairs(target))
        torch.testing.assert_close(
            relative_margin(weak, first, second, target[first], target[second]),
            relative_margin(strong, first, second, target[first], target[second]),
        )
        margin, support = view_consistency(weak, strong, target, "boundary-margin")
        pixel, pixel_support = view_consistency(weak, strong, target, "boundary-pixel")
        torch.testing.assert_close(margin, torch.zeros_like(margin), atol=1e-7, rtol=0)
        self.assertGreater(pixel.item(), 0)
        self.assertEqual(support, 1)
        self.assertEqual(pixel_support, support)

    def test_boundary_pixel_is_the_mean_of_the_same_pair_endpoints(self):
        target = torch.tensor([[[0, 1, 1, 2, 255]]])
        weak = torch.randn((1, 4, 1, 5), generator=torch.Generator().manual_seed(0))
        strong = torch.randn((1, 4, 1, 5), generator=torch.Generator().manual_seed(1))
        per_pixel = jensen_shannon(weak.log_softmax(1), strong.log_softmax(1))[0, 0]
        loss, support = view_consistency(weak, strong, target, "boundary-pixel")
        torch.testing.assert_close(loss, per_pixel[:4].mean())
        self.assertEqual(support, 2)

    def test_nonuniform_boundary_change_has_finite_gradients(self):
        target = torch.tensor([[[0, 1, 255]]])
        weak = torch.zeros(1, 4, 1, 3, requires_grad=True)
        strong = weak.detach().clone()
        strong[0, 0, 0, 0] = 2
        strong.requires_grad_()
        loss, support = view_consistency(weak, strong, target, "boundary-margin")
        self.assertEqual(support, 1)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(weak.grad).all())
        self.assertTrue(torch.isfinite(strong.grad).all())
        self.assertEqual(strong.grad[..., 2].count_nonzero().item(), 0)

    def test_no_boundary_returns_a_differentiable_zero(self):
        target = torch.tensor([[[1, 1, 255]]])
        for mode in ("boundary-pixel", "boundary-margin"):
            weak = torch.zeros(1, 4, 1, 3, requires_grad=True)
            strong = torch.ones(1, 4, 1, 3, requires_grad=True)
            loss, support = view_consistency(weak, strong, target, mode)
            self.assertEqual(support, 0)
            self.assertEqual(loss.item(), 0)
            loss.backward()
            self.assertEqual(weak.grad.count_nonzero().item(), 0)

    def test_boundary_iou_ignores_label_holes_and_the_image_frame(self):
        classes = torch.arange(4).view(1, -1, 1, 1)
        target = torch.zeros(1, 12, 12, dtype=torch.long)
        target[:, :, 6:] = 1
        target[:, 1, 1] = 255
        predicted = target.masked_fill(target == 255, 2).unsqueeze(1)
        metrics = boundary_metrics(boundary_counts(predicted, target, classes))
        self.assertEqual(metrics["mean_boundary_iou"], 1)
        self.assertIsNone(metrics["boundary_iou_by_class"]["Water"])
        empty = torch.zeros_like(target)
        self.assertIsNone(boundary_metrics(boundary_counts(empty.unsqueeze(1), empty, classes))["mean_boundary_iou"])
