"""SWAG-diagonal (Maddox et al., 2019): fit a Gaussian over weights and sample from it.

Starting from the converged (fine-tuned) model, SGD keeps running at a constant
learning rate and the weights are recorded several times per epoch. Their mean and
variance define a diagonal Gaussian. Every weight sample drawn from it gets its
BatchNorm statistics recomputed on training images before it is saved, because the
running statistics of the last SGD step do not match the sampled weights.
"""

import os

import torch
from torch.nn.modules.batchnorm import _BatchNorm
from tqdm import tqdm


def _snapshot_steps(steps_per_epoch, snapshots_per_epoch):
    """Batch indices (within an epoch) after which a snapshot is taken, evenly spaced."""
    k = max(1, min(snapshots_per_epoch, steps_per_epoch))
    return {int((i + 1) * steps_per_epoch / k) - 1 for i in range(k)}


def collect_swag_moments(model, train_loader, optimizer, criterion, device, epochs,
                         snapshots_per_epoch=2, checkpoint_epochs=None):
    """Run SGD and accumulate the first and second moments of the weights.

    Returns ``{epoch: (sum_w, sum_w2, n)}`` for every epoch in ``checkpoint_epochs``
    (default: the last epoch only). Moments are kept on the CPU.
    """
    checkpoint_epochs = set(checkpoint_epochs or [epochs])
    sum_w = {n: torch.zeros_like(p, device="cpu") for n, p in model.named_parameters()}
    sum_w2 = {n: torch.zeros_like(p, device="cpu") for n, p in model.named_parameters()}
    n_snap = 0
    saved = {}
    snap_at = _snapshot_steps(len(train_loader), snapshots_per_epoch)

    model.train()
    for epoch in range(1, epochs + 1):
        for step, (inputs, labels, _) in enumerate(
                tqdm(train_loader, desc=f"SWAG epoch {epoch}/{epochs}", colour="yellow")):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            if hasattr(outputs, "logits"):  # InceptionOutputs
                outputs = outputs.logits
            criterion(outputs, labels).backward()
            optimizer.step()

            if step in snap_at:
                n_snap += 1
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        w = p.detach().cpu()
                        sum_w[n].add_(w)
                        sum_w2[n].add_(w ** 2)

        if epoch in checkpoint_epochs:
            saved[epoch] = ({n: t.clone() for n, t in sum_w.items()},
                            {n: t.clone() for n, t in sum_w2.items()}, n_snap)
    return saved


def update_bn(model, loader, device, max_batches=50):
    """Recompute BatchNorm running statistics with a forward pass over training batches."""
    bns = [m for m in model.modules() if isinstance(m, _BatchNorm)]
    if not bns:
        return
    momenta = {}
    for m in bns:
        m.reset_running_stats()
        momenta[m] = m.momentum
        m.momentum = None  # cumulative average over the batches seen
    was_training = model.training
    model.train()
    with torch.no_grad():
        for i, (inputs, _, _) in enumerate(loader):
            if i >= max_batches:
                break
            model(inputs.to(device))
    for m, mom in momenta.items():
        m.momentum = mom
    model.train(was_training)


def swag_samples(model, moments, num_samples, scale, bn_loader, device, bn_batches=50):
    """Yield ``num_samples`` state dicts drawn from the SWAG Gaussian, each with
    recomputed BatchNorm statistics. ``model`` is modified in place."""
    sum_w, sum_w2, n = moments
    if n == 0:
        raise ValueError("No SWAG snapshots were collected.")
    mean = {k: v / n for k, v in sum_w.items()}
    std = {k: torch.sqrt(torch.clamp(sum_w2[k] / n - mean[k] ** 2, min=1e-8) * scale) for k in mean}
    params = dict(model.named_parameters())
    for _ in range(num_samples):
        with torch.no_grad():
            for k, p in params.items():
                p.copy_((mean[k] + std[k] * torch.randn_like(mean[k])).to(p.device))
        update_bn(model, bn_loader, device, max_batches=bn_batches)
        yield model.state_dict()


def run_swag_sampling(model, train_loader, optimizer, criterion, device, config):
    """Collect SWAG moments and save ``num_samples`` weight samples to
    ``<output_root>/<sampling_id>/swag_sample_<i>.pth``."""
    out_dir = os.path.join(config["output_root"], config["sampling_id"])
    os.makedirs(out_dir, exist_ok=True)

    epochs = config.get("swag_epochs", 10)
    num_samples = config.get("num_samples", 30)
    scale = config.get("swag_scale", 0.5)
    spe = config.get("swag_snapshots_per_epoch", 2)
    bn_batches = config.get("swag_bn_batches", 50)

    print(f"\nPhase 1/2: {epochs} epochs of SGD, {spe} snapshot(s) per epoch...")
    moments = collect_swag_moments(model, train_loader, optimizer, criterion, device, epochs, spe)[epochs]
    print(f"   {moments[2]} snapshots collected")

    print(f"\nPhase 2/2: drawing {num_samples} weight samples (BatchNorm recomputed on {bn_batches} batches each)...")
    samples = swag_samples(model, moments, num_samples, scale, train_loader, device, bn_batches)
    for i, state in enumerate(tqdm(samples, total=num_samples, desc="SWAG Sampling", colour="green")):
        torch.save(state, os.path.join(out_dir, f"swag_sample_{i}.pth"))

    print(f"\nSWAG sampling complete. {num_samples} checkpoints saved to '{out_dir}'")
