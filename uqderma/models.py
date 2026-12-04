"""Backbones with a custom classification head, loaded from a fine-tuned checkpoint."""

import os

import torch
import torch.nn as nn
from torchvision.models import (densenet201, efficientnet_b0, efficientnet_b4,
                                inception_v3, mobilenet_v2, resnet50)

# name -> (constructor, name of the head attribute to replace)
# Backbones are built without pretrained weights: the full fine-tuned
# state dict is loaded from the checkpoint afterwards.
_BACKBONES = {
    "efficientnetb0": (lambda: efficientnet_b0(weights=None), "classifier"),
    "efficientnetb4": (lambda: efficientnet_b4(weights=None), "classifier"),
    "mobilenetv2": (lambda: mobilenet_v2(weights=None), "classifier"),
    "resnet50": (lambda: resnet50(weights=None), "fc"),
    "densenet201": (lambda: densenet201(weights=None), "classifier"),
    "inceptionv3": (
        lambda: inception_v3(weights=None, init_weights=True, aux_logits=False, transform_input=False),
        "fc",
    ),
}

SUPPORTED_ARCHITECTURES = sorted(_BACKBONES)


def get_classification_head(n_classes, num_ftrs, dropout_rate, n_layers):
    if n_layers == 0:
        return nn.Linear(num_ftrs, n_classes)
    if n_layers == 1:
        return nn.Sequential(nn.Dropout(p=dropout_rate), nn.Linear(num_ftrs, n_classes))
    if n_layers == 2:
        hidden = int(0.5 * num_ftrs)
        return nn.Sequential(
            nn.Linear(num_ftrs, hidden), nn.ReLU(), nn.Dropout(p=dropout_rate),
            nn.Linear(hidden, n_classes),
        )
    if n_layers == 3:
        h1, h2 = int(0.75 * num_ftrs), int(0.5 * num_ftrs)
        return nn.Sequential(
            nn.Linear(num_ftrs, h1), nn.ReLU(), nn.Dropout(p=dropout_rate),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(p=dropout_rate),
            nn.Linear(h2, n_classes),
        )
    raise ValueError(f"Unsupported number of head layers: {n_layers}")


def _in_features(head: nn.Module) -> int:
    # EfficientNet / MobileNet use Sequential(Dropout, Linear); the others a bare Linear.
    if isinstance(head, nn.Sequential):
        return head[1].in_features
    return head.in_features


def get_model(architecture, n_classes, device_, path_to_model, dropout_rate=0.25,
              n_layers=2, downloaded=True, verbose=False):
    """Build ``architecture`` with the custom head and load weights from ``path_to_model``.

    ``downloaded`` is accepted for backwards compatibility with old config files and is unused.
    """
    if not os.path.isfile(path_to_model):
        raise FileNotFoundError(f"Model file {path_to_model} not found.")

    architecture = architecture.lower()
    if architecture not in _BACKBONES:
        raise ValueError(f"Architecture {architecture} not supported. Choose from {SUPPORTED_ARCHITECTURES}.")

    build, head_attr = _BACKBONES[architecture]
    model = build()
    num_ftrs = _in_features(getattr(model, head_attr))
    setattr(model, head_attr, get_classification_head(n_classes, num_ftrs, dropout_rate, n_layers))

    if verbose:
        print(f"Loading {architecture} ({n_classes} classes, {n_layers}-layer head) from {path_to_model}")

    state_dict = torch.load(path_to_model, map_location=device_)
    if architecture == "inceptionv3":
        # The model is built without the auxiliary head, so AuxLogits weights saved
        # during training are dropped. Anything else that does not match is an error.
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("AuxLogits.")}
    model.load_state_dict(state_dict, strict=True)
    return model.to(device_)
