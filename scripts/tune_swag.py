"""Choose the SWAG number of epochs and learning rate on the validation set.

SWAG runs on the training set exactly as in run_sampling.py. Each candidate setting
(learning rate x number of epochs) is then scored on the *validation* set by the
negative log-likelihood (NLL) of the averaged SWAG prediction. The test set is never used.

For each learning rate, one run of max(epochs) epochs is enough: the statistics are
saved after each epoch in the grid, so 5 and 10 epochs come from the same run.

    python scripts/tune_swag.py --settings configs/local.yaml
    python scripts/tune_swag.py --settings configs/local.yaml --task multiclass --arch resnet50 \\
        --lrs 0.001 0.0001 --epochs 5 10

Writes <results_dir>/swag_tuning/<task>_<arch>_swag_tuning.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generate_configs import _find_model  # noqa: E402
from uqderma.config import load_settings  # noqa: E402
from uqderma.data import get_dataloader, get_norm  # noqa: E402
from uqderma.evaluation.metrics import calculate_multi_bin_ece  # noqa: E402
from uqderma.models import get_model  # noqa: E402
from uqderma.sampling.swag import collect_swag_moments, swag_samples  # noqa: E402
from uqderma.utils import get_device, set_seed  # noqa: E402


def predict_probs(model, loader, device):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            out = model(x.to(device))
            probs.append(torch.softmax(out, dim=-1).cpu())
            labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def score(probs, labels):
    """Full NLL (from the probability of the true class), accuracy, top-1 ECE, mean confidence."""
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0))))
    pred, conf = probs.argmax(1), probs.max(1)
    correct = (pred == labels).astype(int)
    return {"Val_NLL": nll, "Val_Accuracy": correct.mean(), "Val_ECE": calculate_multi_bin_ece(correct, conf),
            "Val_Mean_Conf": conf.mean()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", default="configs/default.yaml")
    parser.add_argument("--task", default="multiclass", choices=["binary", "multiclass"])
    parser.add_argument("--arch", default="resnet50")
    parser.add_argument("--lrs", nargs="+", type=float, default=[1e-3, 1e-4])
    parser.add_argument("--epochs", nargs="+", type=int, default=[5, 10])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    settings = load_settings(args.settings)
    paths, exp = settings["paths"], settings["experiment"]
    n = exp["samples"]
    device = get_device(args.device)
    num_samples = n.get("swag", 30)
    spe = n.get("swag_snapshots_per_epoch", 2)
    bn_batches = n.get("swag_bn_batches", 50)
    seed = exp.get("random_seed", 42)

    sub = paths["binary_models_subdir"] if args.task == "binary" else paths["multiclass_models_subdir"]
    task_dir = os.path.join(paths["models_dir"], sub)
    base_path = _find_model(task_dir, os.listdir(task_dir), args.arch, paths["base_weights_filename"])
    labels = exp["labels"][args.task]
    data_path = paths["data_binary"] if args.task == "binary" else paths["data_multiclass"]
    model_kw = dict(dropout_rate=exp["dropout_rate"], n_layers=exp["n_layers"], verbose=False)
    print(f"Base model: {base_path}")

    train_loader, _, val_loader = get_dataloader(
        [exp["image_size"]] * 2, data_path, labels, norm=get_norm(args.arch),
        batch_size=exp["batch_size_sampling"], random_seed=seed, validation=True)

    model = get_model(args.arch, len(labels), device, base_path, **model_kw)
    rows = [{"Setting": "SingleModel (reference)", "LR": "", "Epochs": "", "Snapshots": "",
             **score(*predict_probs(model, val_loader, device))}]
    print(f"Reference single model: {rows[0]}")

    for lr in args.lrs:
        set_seed(seed)
        model = get_model(args.arch, len(labels), device, base_path, **model_kw)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
        moments = collect_swag_moments(model, train_loader, optimizer, torch.nn.CrossEntropyLoss(), device,
                                       max(args.epochs), spe, checkpoint_epochs=args.epochs)
        for ep in sorted(args.epochs):
            probs_sum, y = None, None
            for state in swag_samples(model, moments[ep], num_samples, 0.5, train_loader, device, bn_batches):
                p, y = predict_probs(model, val_loader, device)
                probs_sum = p if probs_sum is None else probs_sum + p
            row = {"Setting": f"SWAG lr={lr:g}, {ep} epochs", "LR": lr, "Epochs": ep, "Snapshots": moments[ep][2],
                   **score(probs_sum / num_samples, y)}
            rows.append(row)
            print(row)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    swag = df[df["Setting"] != "SingleModel (reference)"]
    best = swag.loc[swag["Val_NLL"].idxmin()]
    df["Chosen"] = ["" if i != best.name else "<- lowest validation NLL" for i in df.index]

    out_dir = os.path.join(paths["results_dir"], "swag_tuning")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{args.task}_{args.arch}_swag_tuning.csv")
    df.round(4).to_csv(out, index=False)
    print(f"\n{df.round(4).to_string(index=False)}\n\nSaved to {out}")
    print(f"Set in the settings file: swag_epochs: {int(best['Epochs'])}, swag_lr: {best['LR']:g}")


if __name__ == "__main__":
    main()
