import unittest

import torch

from groundcover.smg import RADIUS, distance_target, geometry_loss, mix_style
from groundcover.unet import UNet


class SMGTest(unittest.TestCase):
    def test_geometry_uses_known_edges_not_frame_or_void(self):
        mask = torch.zeros(1, 24, 32, dtype=torch.long)
        mask[..., 16:] = 1
        mask[0, 0, 0] = 255
        distance, support = distance_target(mask)
        expected = torch.tensor([min(RADIUS, abs(x - (15 if x < 16 else 16))) / RADIUS for x in range(32)])
        torch.testing.assert_close(distance[0, 0, 23], expected)
        self.assertTrue((support[0, 0, :10, :10] == 0).all())
        self.assertEqual(support[0, 0, 10, 0].item(), 1)
        self.assertEqual(distance[0, 0, 0, 0].item(), 1)
        raw = torch.zeros(2, 1, 24, 32, requires_grad=True)
        loss, count = geometry_loss(raw, mask.fill_(255), views=2)
        loss.backward()
        self.assertEqual((loss.item(), count.item(), raw.grad.abs().sum().item()), (0, 0, 0))

    def test_style_pairs_images_not_views_and_is_repeatable(self):
        features = torch.tensor([0., 1., 8., 9.]).reshape(4, 1, 1, 1).expand(-1, 1, 4, 4)
        mixed = mix_style(features, 2, 1)
        self.assertFalse(torch.equal(mixed, features))
        torch.testing.assert_close(mixed[1::2] - mixed[::2], torch.ones_like(mixed[::2]))
        torch.testing.assert_close(mixed, mix_style(features, 2, 1))
        torch.testing.assert_close(mix_style(features[:2], 2, 1), features[:2])

    def test_forward_and_gradient_for_each_ablation(self):
        x = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
        torch.manual_seed(42)
        reference = UNet("cpu", "fp32").eval()(x).detach()
        for components in ("m", "mg", "smg", "sg", "sm"):
            with self.subTest(components=components):
                torch.manual_seed(42)
                model = UNet("cpu", "fp32", components)
                with torch.no_grad():
                    torch.testing.assert_close(model.eval()(x, views=2, style_seed=1), reference)
                with_geometry = "g" in components
                out = model.train()(x, views=2, style_seed=1, geometry=with_geometry)
                logits = out[0] if with_geometry else out
                loss = logits.square().mean()
                if with_geometry:
                    aux, _ = geometry_loss(out[1], torch.zeros(2, 32, 32, dtype=torch.long), 2)
                    loss = loss + aux
                loss.backward()
                for head, expected in ((model.coarse_head, "m" in components),
                                       (model.geometry_head, with_geometry)):
                    self.assertEqual(head is not None, expected)
                    if expected:
                        self.assertTrue(torch.isfinite(head.weight.grad).all())
                        self.assertGreater(head.weight.grad.norm().item(), 0)
