"""Draw posterior weight samples (SWAG or SGLD) for one sampling config.

Skips the run if matching samples already exist in the output folder.

    python scripts/run_sampling.py --config <generated_configs>/sampling/binary_resnet50_SWAG_sampling.json
"""

import argparse
import json
import os

import torch

from uqderma.data import get_dataloader, get_norm
from uqderma.models import get_model
from uqderma.sampling import run_sgld_sampling, run_swag_sampling
from uqderma.utils import get_device


def is_already_sampled(config) -> bool:
    out_dir = os.path.join(config["output_root"], config["sampling_id"])
    param_file = os.path.join(out_dir, "sampling_params.json")
    if not os.path.exists(param_file):
        return False

    with open(param_file, "r") as f:
        saved = json.load(f)

    keys = ["method", "num_samples", "lr", "batch_size", "image_shape", "n_layers", "dropout_rate"]
    if config["method"] == "SGLD":
        keys += ["burnin_steps", "sample_interval"]
    elif config["method"] == "SWAG":
        keys += ["swag_epochs", "swag_scale", "swag_lr", "swag_snapshots_per_epoch", "swag_bn_batches"]

    for k in keys:
        if str(saved.get(k)) != str(config.get(k)):
            print(f"Cache mismatch on '{k}': old={saved.get(k)} new={config.get(k)}")
            return False

    expected = config.get("num_samples", 30)
    found = len([f for f in os.listdir(out_dir) if f.endswith(".pth")])
    if found < expected:
        print(f"Cache incomplete: found {found}/{expected} .pth files. Re-running.")
        return False
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    device = get_device(args.device)

    with open(args.config, "r") as f:
        configs = json.load(f)

    for cfg in configs:
        out_dir = os.path.join(cfg["output_root"], cfg["sampling_id"])
        if is_already_sampled(cfg):
            print(f"\nSKIPPING SAMPLING: {cfg['sampling_id']} (matching samples found in '{out_dir}')")
            continue

        model = get_model(
            cfg["architecture"], cfg["num_classes"], device, cfg["base_model_path"],
            dropout_rate=cfg.get("dropout_rate", 0.25), n_layers=cfg.get("n_layers", 2),
            downloaded=cfg.get("downloaded", True), verbose=cfg.get("verbose", False),
        )

        train_loader, _ = get_dataloader(
            model_input_image_shape=cfg["image_shape"], input_path=cfg["data_path"],
            labels=cfg["labels"], norm=get_norm(cfg["architecture"]),
            batch_size=cfg["batch_size"], random_seed=cfg.get("random_seed", 1),
        )

        if cfg["method"] == "SGLD":
            run_sgld_sampling(cfg, model, train_loader, device)
        elif cfg["method"] == "SWAG":
            print("\n" + "=" * 60 + f"\nSAMPLING POSTERIOR: {cfg['sampling_id']} (SWAG)\n" + "=" * 60)
            optimizer = torch.optim.SGD(model.parameters(), lr=cfg.get("swag_lr", cfg["lr"]),
                                        momentum=0.9, weight_decay=1e-4)
            criterion = torch.nn.CrossEntropyLoss()
            run_swag_sampling(model, train_loader, optimizer, criterion, device, cfg)
        else:
            raise ValueError(f"Unknown sampling method: {cfg['method']}")

        with open(os.path.join(out_dir, "sampling_params.json"), "w") as f:
            json.dump(cfg, f, indent=4)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
