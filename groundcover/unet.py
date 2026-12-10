"""Four-class U-Net initialized entirely by PyTorch, without external weights."""
import torch
from torch import nn
from torch.nn import functional as F

from .data import CLASS_NAMES
from .smg import mix_style

def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, device, precision, components=""):
        if components not in ("", "s", "m", "g", "sm", "sg", "mg", "smg"):
            raise ValueError(f"Unknown SMG components: {components}")
        super().__init__()
        self.components = components
        self.device_type = torch.device(device).type
        self.mixed_precision = precision == "bf16"
        widths = (32, 64, 128, 256)
        self.encoder = nn.ModuleList(conv_block(src, dst) for src, dst in zip((3, *widths[:-1]), widths))
        self.bottleneck = conv_block(widths[-1], 384)
        decoder_widths = widths[::-1]
        self.upsample = nn.ModuleList(
            nn.Conv2d(src, dst, 1, bias=False)
            for src, dst in zip((384, *decoder_widths[:-1]), decoder_widths)
        )
        self.decoder = nn.ModuleList(conv_block(2 * width, width) for width in decoder_widths)
        self.classifier = nn.Conv2d(widths[0], len(CLASS_NAMES), 1)
        self.geometry_head = nn.Conv2d(widths[0], 1, 1) if "g" in components else None
        self.coarse_head = nn.Conv2d(widths[1], len(CLASS_NAMES), 1) if "m" in components else None
        if self.coarse_head is not None:
            nn.init.zeros_(self.coarse_head.weight)
            nn.init.zeros_(self.coarse_head.bias)
        self.to(device=device, memory_format=torch.channels_last)

    def forward(self, rgb, output_size=None, *, views=1, style_seed=None, geometry=False):
        with torch.autocast(self.device_type, dtype=torch.bfloat16, enabled=self.mixed_precision):
            features = (rgb.float() / 127.5 - 1).contiguous(memory_format=torch.channels_last)
            skips = []
            for level, block in enumerate(self.encoder):
                features = block(features)
                if level == 0 and self.training and "s" in self.components and style_seed is not None:
                    features = mix_style(features, views, style_seed)
                skips.append(features)
                features = F.max_pool2d(features, 2)
            features = self.bottleneck(features)
            coarse = None
            for level, (projection, block, skip) in enumerate(zip(self.upsample, self.decoder, reversed(skips))):
                features = F.interpolate(projection(features), size=skip.shape[-2:],
                                         mode="bilinear", align_corners=False)
                features = block(torch.cat((features, skip), dim=1))
                if level == len(self.decoder) - 2 and self.coarse_head is not None:
                    coarse = self.coarse_head(features).float()
            logits = self.classifier(features).float()
            if coarse is not None:
                logits = logits + F.interpolate(coarse, size=logits.shape[-2:], mode="bilinear", align_corners=False)
            if geometry:
                return logits, self.geometry_head(features)
        if output_size is not None and output_size != logits.shape[-2:]:
            logits = F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)
        return logits
