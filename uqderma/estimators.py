"""Uncertainty estimators.

Each estimator returns ``(probs, labels, filenames)``. ``probs`` has shape
``(N, C)`` for a single model and ``(S, N, C)`` for sampling-based methods
(S = number of dropout masks / augmentations / ensemble members).
"""

import numpy as np
import torch
from torch import nn
from torchvision.ops import StochasticDepth
from tqdm import tqdm

from uqderma.config import ExperimentConfig
from uqderma.models import get_model


def _to_output(logits, softmax=True, temperature=1.0):
    """Apply temperature scaling to logits and (optionally) softmax."""
    if temperature != 1.0:
        logits = logits / temperature
    return torch.softmax(logits, dim=-1).cpu() if softmax else logits.cpu()


def get_single_path(paths):
    return paths[0] if isinstance(paths, list) else paths


class BaseEstimator:
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def _load_model(self, path):
        return get_model(
            architecture=self.config.architecture,
            n_classes=self.config.num_classes,
            device_=self.config.device,
            path_to_model=path,
            dropout_rate=getattr(self.config, "dropout_rate", 0.25),
            n_layers=getattr(self.config, "n_layers", 2),
            downloaded=getattr(self.config, "downloaded", True),
            verbose=getattr(self.config, "verbose", False),
        )

    def _predict(self, model, loader, softmax=True, temperature=1.0, aug_fn=None):
        all_p, all_y, all_names = [], [], []
        model.to(self.config.device)
        with torch.no_grad():
            for inputs, labels, filenames in loader:
                if aug_fn is not None:
                    inputs = torch.stack([aug_fn(img) for img in inputs])
                out = model(inputs.to(self.config.device))
                all_p.append(_to_output(out, softmax, temperature))
                all_y.append(labels.cpu())
                all_names.extend(filenames)
        return torch.cat(all_p).numpy(), torch.cat(all_y).numpy(), all_names


class SingleModelEstimator(BaseEstimator):
    def get_samples(self, loader, softmax=True, temperature=1.0):
        model = self._load_model(get_single_path(self.config.weight_path)).eval()
        return self._predict(model, loader, softmax=softmax, temperature=temperature)


def force_dropout_on(m):
    if isinstance(m, (nn.Dropout, nn.Dropout2d, StochasticDepth)):
        m.train()


class MCDropoutEstimator(BaseEstimator):
    def get_samples(self, loader, num_samples=30, softmax=True, temperature=1.0):
        model = self._load_model(get_single_path(self.config.weight_path)).eval()
        model.apply(force_dropout_on)  # BatchNorm stays in eval mode
        samples, y, names = [], None, None
        for _ in tqdm(range(num_samples), desc="MCD Sampling"):
            probs, y_s, names_s = self._predict(model, loader, softmax, temperature)
            samples.append(probs)
            if y is None:
                y, names = y_s, names_s
        return np.array(samples), y, names


class TTAEstimator(BaseEstimator):
    def get_samples(self, loader, aug_fn, num_samples=10, softmax=True, temperature=1.0):
        model = self._load_model(get_single_path(self.config.weight_path)).eval()
        samples, y, names = [], None, None
        for _ in tqdm(range(num_samples), desc="TTA Sampling"):
            probs, y_s, names_s = self._predict(model, loader, softmax, temperature, aug_fn=aug_fn)
            samples.append(probs)
            if y is None:
                y, names = y_s, names_s
        return np.array(samples), y, names


class EnsembleEstimator(BaseEstimator):
    """Deep ensembles, and also SWAG/SGLD (one checkpoint per posterior sample)."""

    def get_samples(self, loader, softmax=True, temperature=1.0):
        paths = self.config.weight_path
        paths = paths if isinstance(paths, list) else [paths]
        temps = temperature if isinstance(temperature, list) else [temperature] * len(paths)

        samples, y, names = [], None, None
        for p, t in zip(tqdm(paths, desc="Processing ensemble models"), temps):
            model = self._load_model(p).eval()
            probs, y_s, names_s = self._predict(model, loader, softmax, t)
            samples.append(probs)
            if y is None:
                y, names = y_s, names_s
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return np.array(samples), y, names


def get_estimator(method_name: str, config: ExperimentConfig) -> BaseEstimator:
    if method_name in ("Point", "SingleModel", "Baseline"):
        return SingleModelEstimator(config)
    if method_name == "MCD":
        return MCDropoutEstimator(config)
    if method_name == "TTA":
        return TTAEstimator(config)
    if method_name in ("Ensemble", "SGLD", "SWAG"):
        return EnsembleEstimator(config)
    raise ValueError(f"Unknown method requested: {method_name}")


# Methods whose weight_path is a list of checkpoints (one temperature per checkpoint)
MULTI_CHECKPOINT_METHODS = ("Ensemble", "SGLD", "SWAG")
