"""The three models: a small U-Net written from scratch, a pretrained U-Net and a pretrained SegFormer.

All models return raw logits of shape (B, 4, H, W), one channel per defect type; the sigmoid is
applied inside the loss and at prediction time.
"""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from .config import CLASSES

MODEL_NAMES = ["scratch_unet", "pretrained_unet", "segformer_b2"]


def conv_bn_relu(in_ch, out_ch):
    """One 3x3 convolution followed by batch norm and ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class SimpleUNet(nn.Module):
    """Small U-Net written from scratch: 3 levels and 2 down-sampling steps.

    Height and width of the input must be divisible by 4 (128 and 800 are).
    """

    def __init__(self, in_ch=3, n_classes=4, base=32):
        super().__init__()
        # Encoder: look at the image at three scales
        self.enc1 = conv_bn_relu(in_ch, base)
        self.enc2 = conv_bn_relu(base, base * 2)
        self.enc3 = conv_bn_relu(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)

        # Decoder: go back to full size and re-use the encoder maps (skip connections)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = conv_bn_relu(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = conv_bn_relu(base * 2, base)

        # Head: one output channel per defect type
        self.head = nn.Conv2d(base, n_classes, kernel_size=1)

        # Random start: He initialisation, the standard choice for ReLU networks
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        e1 = self.enc1(x)              # (B,  32, 128, 800)
        e2 = self.enc2(self.pool(e1))  # (B,  64,  64, 400)
        e3 = self.enc3(self.pool(e2))  # (B, 128,  32, 200)

        d2 = self.up2(e3)                            # (B, 64,  64, 400)
        d2 = self.dec2(torch.cat([e2, d2], dim=1))   # skip connection from e2
        d1 = self.up1(d2)                            # (B, 32, 128, 800)
        d1 = self.dec1(torch.cat([e1, d1], dim=1))   # skip connection from e1
        return self.head(d1)                         # raw logits, (B, 4, 128, 800)


def build_model(name, pretrained=True):
    """Create one of the three models. pretrained=False never downloads ImageNet weights."""
    weights = "imagenet" if pretrained else None
    if name == "scratch_unet":
        return SimpleUNet()
    if name == "pretrained_unet":
        return smp.Unet("resnet34", encoder_weights=weights, in_channels=3,
                        classes=len(CLASSES), activation=None)
    if name == "segformer_b2":
        return smp.Segformer("mit_b2", encoder_weights=weights, in_channels=3,
                             classes=len(CLASSES), activation=None)
    raise ValueError(f"unknown model: {name}")


def count_params(model):
    """Number of parameters in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def load_model(name, weights_path, device):
    """Build a model without the ImageNet download and load our trained weights, ready for inference."""
    model = build_model(name, pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    return model.to(device).eval()
