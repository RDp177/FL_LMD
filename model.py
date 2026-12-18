"""Segmentation models (segmentation_models_pytorch) for the client tiers and the global student."""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

import config


def build_model(architecture: str, encoder: str) -> nn.Module:
    """Build a segmentation model for the given (architecture, encoder) pair."""
    kwargs = dict(
        encoder_name=encoder,
        encoder_weights=config.ENCODER_WEIGHTS,
        in_channels=3,
        classes=config.NUM_CLASSES,
    )
    if architecture == "deeplabv3plus":
        model = smp.DeepLabV3Plus(**kwargs)
    elif architecture == "unet":
        model = smp.Unet(**kwargs)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    total = sum(p.numel() for p in model.parameters())
    print(f"  [model] {architecture}({encoder}): {total:,} params")
    return model


def forward(model: nn.Module, images: torch.Tensor, labels: torch.Tensor = None):
    """Forward pass; logits at input resolution."""
    logits = model(images)
    loss = None
    if labels is not None:
        loss = _dice_loss(logits, labels.long())
    return logits, loss


def _dice_loss(logits: torch.Tensor, labels: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Soft Dice loss on the landslide class against the ground-truth mask."""
    probs    = torch.softmax(logits, dim=1)[:, 1]
    labels_f = labels.float()
    intersection = (probs * labels_f).sum()
    return 1.0 - (2.0 * intersection + smooth) / (
        probs.sum() + labels_f.sum() + smooth
    )


if __name__ == "__main__":
    for arch, enc in [("deeplabv3plus", "resnet50"), ("unet", "resnet34"), ("unet", "mobilenet_v2")]:
        m = build_model(arch, enc)
        x = torch.randn(2, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
        y = torch.zeros(2, config.IMAGE_SIZE, config.IMAGE_SIZE, dtype=torch.long)
        logits, loss = forward(m, x, y)
        print(f"    Forward OK — logits: {logits.shape}, loss: {loss.item():.4f}")
