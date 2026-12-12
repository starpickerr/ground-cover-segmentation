"""DeepLabV3+ with a randomly initialized output-stride-16 ResNet-50."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
from torchvision.models.segmentation.deeplabv3 import ASPP


class DeepLabPlus(nn.Module):
    components = ""
    geometry_head = None

    def __init__(self, device, precision):
        super().__init__()
        trunk = resnet50(weights=None, replace_stride_with_dilation=[False, False, True])
        self.low = nn.Sequential(trunk.conv1, trunk.bn1, trunk.relu, trunk.maxpool, trunk.layer1)
        self.high = nn.Sequential(trunk.layer2, trunk.layer3, trunk.layer4)
        self.context = ASPP(2048, [6, 12, 18])
        self.detail = nn.Sequential(nn.Conv2d(256, 48, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU())
        self.decoder = nn.Sequential(nn.Conv2d(304, 256, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(256), nn.ReLU(),
                                     nn.Conv2d(256, 256, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(256), nn.ReLU(), nn.Conv2d(256, 4, 1))
        self.bf16 = precision == "bf16"
        self.to(device=device, memory_format=torch.channels_last)

    def forward(self, rgb, output_size=None, *, views=1, style_seed=None, geometry=False):
        with torch.autocast(rgb.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            low = self.low((rgb.float() / 127.5 - 1).contiguous(memory_format=torch.channels_last))
            coarse = self.context(self.high(low))
            coarse = F.interpolate(coarse, size=low.shape[-2:], mode="bilinear", align_corners=False)
            logits = self.decoder(torch.cat([self.detail(low), coarse], dim=1))
        return F.interpolate(logits.float(), size=output_size or rgb.shape[-2:], mode="bilinear", align_corners=False)
