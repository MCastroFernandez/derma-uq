"""Run one UQ method on the test set and save predictions as CSV.

Writes ``<prediction_dir>/<id>_<method>_raw.csv`` (and ``_calibrated.csv`` with
temperature scaling). For ensembles, each member's predictions are also saved
under ``<prediction_dir>/ensemble_<id>_Ensemble/model_XX.csv``.

    python scripts/run_inference.py --config <generated_configs>/inference/binary_resnet50_MCD_inference.json
    python scripts/run_inference.py --config ... --output_mode both --use_val
"""

import argparse
import copy
import json
import os

import numpy as np
import pandas as pd

from uqderma.calibration import fit_temperature
from uqderma.config import ExperimentConfig
from uqderma.data import get_dataloader, get_norm, get_transforms
from uqderma.estimators import MULTI_CHECKPOINT_METHODS, SingleModelEstimator, get_estimator
from uqderma.utils import get_device


def save_predictions(all_probs, all_y, all_names, config, out_path):
    """Average over samples (if any) and save top-1 label + confidence per image."""
    mean_probs = np.mean(all_probs, axis=0) if all_probs.ndim == 3 else all_probs
    label_names = np.array(list(config.labels.keys()) if isinstance(config.labels, dict) else config.labels)
    pd.DataFrame({
        "filename": all_names,
        "prediction": label_names[np.argmax(mean_probs, axis=1)],
        "confidence": np.max(mean_probs, axis=1),
        "ground_truth": label_names[all_y],
    }).to_csv(out_path, index=False)


def _single_model_config(config, weight_path):
    cfg = copy.copy(config)
    cfg.weight_path = weight_path
    return cfg


def fit_temperatures(config, val_ldr, pred_out_dir):
    """Fit one temperature per checkpoint on the validation set and log them to JSON."""
    print("-> Fitting temperatures on the validation set...")
    paths = config.weight_path if isinstance(config.weight_path, list) else [config.weight_path]
    temps, log = [], {}
    for p in paths:
        logits, y, _ = SingleModelEstimator(_single_model_config(config, p)).get_samples(val_ldr, softmax=False)
        t = fit_temperature(logits, y)
        temps.append(t)
        log[os.path.basename(p)] = float(t)
        print(f"   [{os.path.basename(p)}] T = {t:.4f}")

    methods_str = "_".join(config.method_list)
    log_path = os.path.join(pred_out_dir, f"{config.id}_calibration_temperatures.json")
    master = {}
    if os.path.exists(log_path):
        try:
            with open(log_path, "r") as f:
                master = json.load(f)
        except json.JSONDecodeError:
            pass
    master[methods_str] = log
    with open(log_path, "w") as f:
        json.dump(master, f, indent=4)
    print(f"   [Logged {methods_str} temperatures to {log_path}]")
    return temps


def predict(method, estimator, config, test_ldr, temperature):
    if method == "TTA":
        tta = get_transforms(config.image_shape)["tta"]
        return estimator.get_samples(test_ldr, aug_fn=tta, num_samples=config.num_samples, temperature=temperature)
    if method == "MCD":
        return estimator.get_samples(test_ldr, num_samples=config.num_samples, temperature=temperature)
    return estimator.get_samples(test_ldr, temperature=temperature)


def save_ensemble_members(config, test_ldr, pred_out_dir, model_identifier):
    print("\n-> Saving individual ensemble member predictions...")
    if not isinstance(config.weight_path, list):
        print("   weight_path is not a list; skipping member predictions.")
        return
    out_dir = os.path.join(pred_out_dir, f"ensemble_{model_identifier}")
    os.makedirs(out_dir, exist_ok=True)
    for idx, p in enumerate(config.weight_path):
        probs, y, names = SingleModelEstimator(_single_model_config(config, p)).get_samples(test_ldr, softmax=True)
        save_predictions(probs, y, names, config, os.path.join(out_dir, f"model_{idx:02d}.csv"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_mode", choices=["raw", "calibrated", "both"], default="raw",
                        help="Save raw predictions, temperature-scaled ones, or both.")
    parser.add_argument("--use_val", action="store_true",
                        help="Load the validation split (needed for calibration).")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no_ensemble_members", action="store_true",
                        help="Do not save per-member predictions for Ensemble.")
    args = parser.parse_args(argv)
    device = get_device(args.device)

    with open(args.config, "r") as f:
        configs = json.load(f)

    for cfg_dict in configs:
        pred_out_dir = cfg_dict.pop("prediction_dir", "predictions")
        os.makedirs(pred_out_dir, exist_ok=True)
        cfg_dict["device"] = device
        config = ExperimentConfig(**cfg_dict)
        norm = get_norm(config.architecture)

        print(f"\n{'=' * 60}\nINFERENCE FOR: {config.id} | Methods: {config.method_list}\n"
              f"Mode: {args.output_mode.upper()}\n{'=' * 60}")

        loaders = get_dataloader(config.image_shape, config.data_path, config.labels, norm=norm,
                                 batch_size=config.batch_size, validation=args.use_val,
                                 random_seed=getattr(config, "random_seed", 1))
        test_ldr = loaders[1]
        val_ldr = loaders[2] if args.use_val else None

        needs_calibration = args.output_mode in ("calibrated", "both")
        if needs_calibration and val_ldr is None:
            print("WARNING: calibration requested but no validation loader (pass --use_val). "
                  "Skipping calibrated predictions.")
        calibrate = needs_calibration and val_ldr is not None
        opt_temps = fit_temperatures(config, val_ldr, pred_out_dir) if calibrate else []

        for method in config.method_list:
            estimator = get_estimator(method, config)
            model_identifier = f"{config.id}_{method}"
            y_test = names_test = None

            if args.output_mode in ("raw", "both"):
                print(f"\n-> Running {method} (raw)...")
                probs, y_test, names_test = predict(method, estimator, config, test_ldr, 1.0)
                save_predictions(probs, y_test, names_test, config,
                                 os.path.join(pred_out_dir, f"{model_identifier}_raw.csv"))
                print(f"   Saved raw predictions -> {model_identifier}")

            if calibrate:
                print(f"\n-> Running {method} (calibrated)...")
                temp = opt_temps if method in MULTI_CHECKPOINT_METHODS else opt_temps[0]
                probs, y_cal, names_cal = predict(method, estimator, config, test_ldr, temp)
                if y_test is None:
                    y_test, names_test = y_cal, names_cal
                save_predictions(probs, y_test, names_test, config,
                                 os.path.join(pred_out_dir, f"{model_identifier}_calibrated.csv"))
                print(f"   Saved calibrated predictions -> {model_identifier}")

            if method == "Ensemble" and not args.no_ensemble_members:
                save_ensemble_members(config, test_ldr, pred_out_dir, model_identifier)


if __name__ == "__main__":
    main()
