"""The networks we can train. Both the training script and the app build their model here.

resnet18       small and fast; versions v1 to v5
dinov2_small   newer network from Meta (Apache 2.0), pretrained on 142 million pictures; needs timm
"""

import os

import torch
import torch.nn as nn
from torchvision import transforms

NAMES = ["resnet18", "dinov2_small"]
DINO = "vit_small_patch14_reg4_dinov2.lvd142m"
DINO_SIZE = 252  # must be a multiple of 14


NORMALISE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # the colours both networks expect


def eval_transform(img_size):
    """How a picture is prepared for the model when it is judged, in the app and when testing."""
    return transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(), NORMALISE])


def pick_device():
    """The GPU, always. Training, testing and the app stop here if there is none, instead of quietly using the CPU."""
    if torch.backends.mps.is_available():  # Apple Silicon (M1, M2, ...)
        return torch.device("mps")
    if torch.cuda.is_available():  # NVIDIA
        return torch.device("cuda")
    if os.environ.get("ALLOW_CPU") == "1":  # only for checking the code on a computer without a GPU
        return torch.device("cpu")
    raise SystemExit(
        "STOPPED: no GPU found, so nothing was run. This project uses the GPU only.\n"
        "On the Mac, start with: source venv315/bin/activate   and try again."
    )


def build(arch, n_classes, img_size=256, pretrained=False):
    """A new network of this type with n_classes outputs."""
    if arch == "resnet18":
        from torchvision import models

        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, n_classes)
        return model
    if arch == "dinov2_small":
        try:
            import timm
        except ImportError as ex:
            raise SystemExit("This model needs timm. Start with: source venv315/bin/activate") from ex
        if img_size % 14:
            raise SystemExit(
                f"DINOv2 needs an image size that is a multiple of 14, such as {DINO_SIZE} (got {img_size})"
            )
        # global_pool="avg": the answer is based on all patches of the picture, not on one summary token
        return timm.create_model(
            DINO, pretrained=pretrained, num_classes=n_classes, img_size=img_size, global_pool="avg", fc_norm=False
        )  # keep the pretrained final norm in place
    raise SystemExit(f"Unknown model type: {arch}")


def train_groups(model, arch, lr, unfreeze):
    """Freeze everything except the output layer and the last `unfreeze` quarters of the network.
    Returns (optimizer groups, prefixes of the trained layers). Earlier layers learn more slowly."""
    for p in model.parameters():
        p.requires_grad = False
    if arch == "resnet18":
        blocks = [f"layer{i}" for i in range(4, 4 - unfreeze, -1)]
        groups = [{"params": list(model.fc.parameters()), "lr": lr}]
        for depth, name in enumerate(blocks):
            groups.append(
                {
                    "params": list(getattr(model, name).parameters()),
                    "lr": lr if unfreeze == 1 else lr / 3 ** (depth + 1),
                }
            )
    else:
        n = len(model.blocks)  # 12 blocks: each quarter is 3
        blocks = [f"blocks.{i}" for i in range(n - 1, n - 1 - unfreeze * n // 4, -1)]
        head = list(model.head.parameters()) + list(model.norm.parameters()) + list(model.fc_norm.parameters())
        groups = [{"params": head, "lr": lr}]
        for depth, name in enumerate(blocks):
            groups.append(
                {"params": list(model.blocks[int(name.split(".")[1])].parameters()), "lr": lr * 0.1 * 0.8**depth}
            )
    for g in groups:
        for p in g["params"]:
            p.requires_grad = True
    return groups, blocks


@torch.no_grad()
def activation_map(model, x, pick):
    """ResNet only: which parts of one picture drove a class. pick(scores) -> class number. Returns a small 2-D map."""
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    feat = model.layer4(model.layer3(model.layer2(model.layer1(x))))[0]
    k = pick(model.fc(feat.mean((1, 2))))
    return torch.einsum("c,chw->hw", model.fc.weight[k], feat).cpu()
