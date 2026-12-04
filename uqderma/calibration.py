"""Temperature scaling."""

import numpy as np
from scipy.special import softmax


def _nll(logits, labels, T):
    probs = softmax(logits / T, axis=1)
    true_probs = probs[np.arange(len(labels)), labels]
    return -np.mean(np.log(np.clip(true_probs, 1e-9, 1.0)))


def fit_temperature(val_logits, val_labels, t_min=0.1, t_max=5.0, n_steps=100):
    """Fit a single temperature T by minimising validation NLL over a grid.

    A grid search is used instead of L-BFGS because the optimiser tended to
    stall at the initial value T=1.
    """
    grid = np.linspace(t_min, t_max, n_steps)
    losses = [_nll(val_logits, val_labels, t) for t in grid]
    return round(float(grid[int(np.argmin(losses))]), 3)
