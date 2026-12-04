"""Preconditioned SGLD (Li et al., 2016) and the posterior-sampling loop."""

import os

import torch
from torch.optim import Optimizer
from tqdm import tqdm


class pSGLD(Optimizer):
    def __init__(self, params, lr=1e-2, weight_decay=1e-4, data_size=1, rho=0.9, epsilon=1e-7, burnin=0):
        defaults = dict(lr=lr, weight_decay=weight_decay, data_size=data_size,
                        rho=rho, epsilon=epsilon, burnin=burnin)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["v"] = torch.zeros_like(p)

                v = state["v"]
                grad = p.grad
                v.mul_(group["rho"]).addcmul_(grad, grad, value=1 - group["rho"])
                state["step"] += 1

                preconditioner = 1 / (torch.sqrt(v) + group["epsilon"])

                if group["weight_decay"] != 0:
                    grad.add_(p, alpha=group["weight_decay"] / group["data_size"])

                noise = None
                if state["step"] > group["burnin"]:
                    # Update is -lr/2 * G * grad, so the matching noise is N(0, lr * G)
                    # (Li et al., 2016), scaled by 1/data_size like the gradient term.
                    noise_std = torch.sqrt(lr * preconditioner) / group["data_size"]
                    noise = torch.randn_like(p) * noise_std

                p.add_(preconditioner * grad, alpha=-0.5 * lr * group["data_size"])
                if noise is not None:
                    p.add_(noise)

        return loss


def _sgld_step(model, batch, optimizer, criterion, device):
    inputs, labels, _ = batch
    inputs, labels = inputs.to(device), labels.to(device)
    optimizer.zero_grad()
    outputs = model(inputs)
    if hasattr(outputs, "logits"):  # InceptionOutputs
        outputs = outputs.logits
    criterion(outputs, labels).backward()
    optimizer.step()


def run_sgld_sampling(config, model, train_loader, device):
    print("\n" + "=" * 60 + f"\nSAMPLING POSTERIOR: {config['sampling_id']} (SGLD)\n" + "=" * 60)
    optimizer = pSGLD(model.parameters(), lr=config["lr"], weight_decay=5e-4)
    criterion = torch.nn.CrossEntropyLoss()
    out_dir = os.path.join(config["output_root"], config["sampling_id"])
    os.makedirs(out_dir, exist_ok=True)
    model.train()

    def batches():
        while True:  # restart the loader when exhausted
            yield from train_loader

    stream = batches()

    burnin = config.get("burnin_steps", 20)
    print(f"\nPhase 1/2: {burnin} burn-in steps...")
    for _ in tqdm(range(burnin), desc="SGLD Burn-in", colour="yellow"):
        _sgld_step(model, next(stream), optimizer, criterion, device)

    num_samples = config.get("num_samples", 30)
    interval = config.get("sample_interval", 50)
    print(f"\nPhase 2/2: collecting {num_samples} samples (every {interval} steps)...")
    for i in tqdm(range(num_samples), desc="SGLD Sampling", colour="green"):
        for _ in range(interval):
            _sgld_step(model, next(stream), optimizer, criterion, device)
        torch.save(model.state_dict(), os.path.join(out_dir, f"sgld_sample_{i}.pth"))

    print(f"\nSGLD sampling complete. {num_samples} checkpoints saved to '{out_dir}'")
