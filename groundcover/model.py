"""Verified DINOv3 ViT-L/16 weights and frozen-feature segmentation heads."""
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from transformers import DINOv3ViTModel

from .data import CLASS_NAMES, sha256

COMMON_HASHES = {
    "config.json": "135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5",
    "LICENSE.md": "25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e",
}
WEIGHT_SIZE = 1212559808
PARAMETERS = 303129600
PATCH = 16
INTERMEDIATE_BLOCKS = (4, 11, 17, 23)  # zero-based; Meta's four-layer ViT-L probe


class Weights(NamedTuple):
    model_id: str
    pretraining: str
    modelscope_revision: str
    file_revision: str
    hf_revision: str
    hf_pointer_oid: str
    sha256: str
    processor_sha256: str


WEIGHTS = {
    "sat493m": Weights(
        "facebook/dinov3-vitl16-pretrain-sat493m", "SAT-493M",
        "a993a98ceb649a650b1481954912563615ff4077", "030b53456f18025574ce7ca1023b899fde820da7",
        "f692fa42da72c6797b67cd73494a168d1120d3ee", "c15c99d86356b1cabc19a0b6b53ded2c774abd97",
        "4e6356d992c1301b5e7c275f465e47296c5c4ad17052e262b29fc21e82ccc698",
        "75df1d1f640a714fc160a5041554c5624e5d0cc4c81af2ca7695725f2c9d8c01",
    ),
    "lvd1689m": Weights(
        "facebook/dinov3-vitl16-pretrain-lvd1689m", "LVD-1689M",
        "master", "bab39f7f4023c45534a5326e9378edc5b2016e48",
        "ea8dc2863c51be0a264bab82070e3e8836b02d51", "5fe30316feaa07b25590197bfad7216e9747863d",
        "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179",
        "960c41d1f3a7778b936365769a2d90550b318a6c0a53a0296957adacfe5e0dd7",
    ),
}


def verify_files(root: Path, weights: Weights):
    weight_file = root / "model.safetensors"
    if not weight_file.is_file() or weight_file.stat().st_size != WEIGHT_SIZE:
        raise ValueError(f"Missing or truncated {weights.pretraining} model at {weight_file}")
    hashes = {**COMMON_HASHES, "model.safetensors": weights.sha256,
              "preprocessor_config.json": weights.processor_sha256}
    for name, expected in hashes.items():
        if sha256(root / name) != expected:
            raise ValueError(f"{root / name} does not match the published {weights.pretraining} SHA-256")
    # The Meta Hugging Face tree exposes the Git blob ID of the canonical LFS pointer.
    # Its SHA-256 field can be checked against that ID without opening the gated weights.
    pointer = (
        "version https://git-lfs.github.com/spec/v1\n"
        f"oid sha256:{weights.sha256}\nsize {WEIGHT_SIZE}\n"
    ).encode()
    upstream_oid = hashlib.sha1(f"blob {len(pointer)}\0".encode() + pointer).hexdigest()
    if upstream_oid != weights.hf_pointer_oid:
        raise ValueError("ModelScope checksum does not match Meta's upstream Git LFS pointer")
    config = json.loads((root / "config.json").read_text())
    expected = {
        "architectures": ["DINOv3ViTModel"], "model_type": "dinov3_vit",
        "patch_size": PATCH, "num_register_tokens": 4, "hidden_size": 1024,
        "num_hidden_layers": 24, "num_attention_heads": 16, "num_channels": 3,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Not a DINOv3 ViT-L/16 with four register tokens")
    return config


class FourLayerHead(nn.Module):
    """Patch-wise layer selection or an equally sized additive control."""

    def __init__(self, channels_per_layer, layer_count, class_count, adaptive):
        super().__init__()
        self.in_channels = channels_per_layer * layer_count
        self.layer_count = layer_count
        self.class_count = class_count
        self.adaptive = adaptive
        self.classifier = nn.Conv2d(self.in_channels, class_count, kernel_size=1)
        outputs = layer_count if adaptive else class_count
        self.modulation = nn.Conv2d(self.in_channels, outputs, kernel_size=1)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, grid):
        modulation = self.modulation(grid)
        if not self.adaptive:
            return self.classifier(grid) + modulation.tanh()

        # Split the same 1x1 classifier into four per-layer contributions.
        weights = self.classifier.weight.unflatten(1, (self.layer_count, -1))
        weights = weights.transpose(0, 1).flatten(0, 1)
        per_layer = F.conv2d(grid, weights, groups=self.layer_count)
        per_layer = per_layer.unflatten(1, (self.layer_count, self.class_count))
        # Uniform gates initially recover the original sum, including its scale.
        gates = modulation.softmax(dim=1).unsqueeze(2) * self.layer_count
        return (per_layer * gates).sum(dim=1) + self.classifier.bias.view(1, -1, 1, 1)


class LinearSegmenter(nn.Module):
    def __init__(self, model_dir, device, precision, backbone="sat493m", head_type="last"):
        super().__init__()
        self.weights = WEIGHTS[backbone]
        self.head_type = head_type
        verify_files(model_dir, self.weights)
        dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        model, loading = DINOv3ViTModel.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True,
            dtype=dtype, attn_implementation="sdpa", output_loading_info=True,
        )
        if any(loading.values()):
            raise ValueError(f"Pretrained tensors were not loaded exactly: {loading}")
        if sum(p.numel() for p in model.parameters()) != PARAMETERS:
            raise ValueError("Unexpected pretrained parameter count")
        self.backbone = model.requires_grad_(False).eval()
        self.multilayer = head_type != "last"
        feature_layers = len(INTERMEDIATE_BLOCKS) if self.multilayer else 1
        if head_type in ("multilayer-gated", "multilayer-additive"):
            self.head = FourLayerHead(1024, feature_layers, len(CLASS_NAMES),
                                      adaptive=head_type == "multilayer-gated")
        else:
            kernel = 3 if head_type == "multilayer-conv" else 1
            self.head = nn.Conv2d(1024 * feature_layers, len(CLASS_NAMES), kernel_size=kernel, padding=kernel // 2)
        processor = json.loads((model_dir / "preprocessor_config.json").read_text())
        self.register_buffer("mean", torch.tensor(processor["image_mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(processor["image_std"]).view(1, 3, 1, 1))
        self.to(device)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, rgb, output_size=None):
        height, width = rgb.shape[-2:]
        if height % PATCH or width % PATCH:
            raise ValueError("Model input dimensions must both be divisible by 16")
        with torch.no_grad():
            x = (rgb.float().mul_(1 / 255) - self.mean) / self.std
            outputs = self.backbone(pixel_values=x.to(self.backbone.dtype), output_hidden_states=self.multilayer)
            patches = outputs.last_hidden_state[:, 5:]
            if self.multilayer:
                # Hidden-state 0 is the embedding; use the final norm on each intermediate block.
                intermediate = [self.backbone.norm(outputs.hidden_states[index + 1][:, 5:])
                                for index in INTERMEDIATE_BLOCKS[:-1]]
                patches = torch.cat([*intermediate, patches], dim=-1)
            grid = patches.transpose(1, 2).reshape(rgb.shape[0], self.head.in_channels,
                                                   height // PATCH, width // PATCH)
        logits = self.head(grid.float())
        return F.interpolate(logits, size=output_size or (height, width),
                             mode="bilinear", align_corners=False)
