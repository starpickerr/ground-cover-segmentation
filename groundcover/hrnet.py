"""Randomly initialized HRNet-W18 with a four-resolution segmentation head."""
import torch
from timm import create_model
from torch import nn
from torch.nn import functional as F


class HRNetSegmentation(nn.Module):
    components = ""
    geometry_head = None

    def __init__(self, device, precision, detail=False):
        super().__init__()
        self.backbone = create_model(
            "hrnet_w18", pretrained=False, features_only=True,
            feature_location="", out_indices=(0, 1, 2, 3, 4) if detail else (1, 2, 3, 4),
        )
        channels = sum(self.backbone.feature_info.channels()[-4:])
        self.classifier = nn.Conv2d(channels, 4, kernel_size=1)
        self.refine = None
        if detail:
            shallow_channels = self.backbone.feature_info.channels()[0]
            self.refine = nn.Sequential(nn.Conv2d(shallow_channels + 4, 16, 3, padding=1),
                                        nn.ReLU(), nn.Conv2d(16, 4, 1))
            nn.init.zeros_(self.refine[-1].weight)
            nn.init.zeros_(self.refine[-1].bias)
        self.mixed_precision = precision == "bf16"
        self.to(device=device, memory_format=torch.channels_last)

    def forward(self, rgb, output_size=None, *, views=1, style_seed=None, geometry=False):
        if geometry:
            raise ValueError("The HRNet comparison has no geometry head")
        with torch.autocast(rgb.device.type, dtype=torch.bfloat16, enabled=self.mixed_precision):
            image = (rgb.float() / 127.5 - 1).contiguous(memory_format=torch.channels_last)
            features = self.backbone(image)
            high, *coarse = features[-4:]
            aligned = [F.interpolate(x, size=high.shape[-2:], mode="bilinear", align_corners=False)
                       for x in coarse]
            logits = self.classifier(torch.cat([high, *aligned], dim=1))
            if self.refine is not None:
                shallow = features[0]
                base = F.interpolate(logits, size=shallow.shape[-2:], mode="bilinear", align_corners=False)
                residual = self.refine(torch.cat([shallow, base], dim=1))
                target = output_size or rgb.shape[-2:]
                return (F.interpolate(logits.float(), size=target, mode="bilinear", align_corners=False)
                        + F.interpolate(residual.float(), size=target, mode="bilinear", align_corners=False))
        return F.interpolate(logits.float(), size=output_size or rgb.shape[-2:],
                             mode="bilinear", align_corners=False)
