"""Write one JSON config per (task, architecture, method).

Output: <configs_dir>/generated_configs_<timestamp>/{sampling,inference}/*.json

    python scripts/generate_configs.py --settings configs/default.yaml
"""

import argparse
import json
import os
from datetime import datetime

from uqderma.config import load_settings

DEBUG_SAMPLES = dict(mcd=2, tta=2, swag=2, swag_epochs=1, swag_bn_batches=2, sgld=2, sgld_burnin=2, sgld_interval=1)


def _find_model(task_dir, entries, arch, weights_filename):
    """Base model for ``arch``: a matching .pth file or folder (ignoring ensemble folders)."""
    name = next((f for f in entries if arch.lower() in f.lower() and "ensemble" not in f.lower()), None)
    if name is None:
        return None
    path = os.path.join(task_dir, name)
    if os.path.isfile(path) and path.endswith(".pth"):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(path, weights_filename))


def _find_ensemble_members(task_dir, entries, arch, weights_filename):
    name = next((f for f in entries if "ensemble" in f.lower() and arch.lower() in f.lower()), None)
    if name is None:
        return None, None
    ens_dir = os.path.join(task_dir, name)
    members = []
    for m in sorted(os.listdir(ens_dir)):  # sorted so member order (model_XX) is stable across OSes
        m_path = os.path.join(ens_dir, m)
        if os.path.isfile(m_path) and m_path.endswith(".pth"):
            members.append(m_path)
        elif os.path.isdir(m_path):
            members.append(os.path.normpath(os.path.join(m_path, weights_filename)))
    return name, members


def generate_configs(settings: dict) -> str:
    paths, exp = settings["paths"], settings["experiment"]
    n = dict(exp["samples"])
    if exp.get("debug"):
        print("\nWARNING: debug mode is on (tiny sample counts).\n")
        n.update(DEBUG_SAMPLES)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(paths["configs_dir"], f"generated_configs_{timestamp}")
    sampling_dir = os.path.join(output_dir, "sampling")
    inference_dir = os.path.join(output_dir, "inference")
    os.makedirs(sampling_dir, exist_ok=True)
    os.makedirs(inference_dir, exist_ok=True)

    sampling_out = os.path.normpath(paths["sampling_dir"])
    img_shape = [exp["image_size"], exp["image_size"]]
    weights_fn = paths["base_weights_filename"]

    all_tasks = {
        "binary": dict(folder=os.path.join(paths["models_dir"], paths["binary_models_subdir"]),
                       classes=2, labels=exp["labels"]["binary"],
                       data_path=os.path.normpath(paths["data_binary"])),
        "multiclass": dict(folder=os.path.join(paths["models_dir"], paths["multiclass_models_subdir"]),
                           classes=4, labels=exp["labels"]["multiclass"],
                           data_path=os.path.normpath(paths["data_multiclass"])),
    }

    # Fields shared by every config
    common = dict(dropout_rate=exp["dropout_rate"], n_layers=exp["n_layers"], verbose=exp["verbose"],
                  random_seed=exp["random_seed"], downloaded=True)

    total_files = 0
    for task_name in exp["tasks"]:
        task = all_tasks[task_name]
        if not os.path.exists(task["folder"]):
            print(f"ERROR: {task_name} folder not found: {task['folder']}")
            continue
        entries = os.listdir(task["folder"])

        for arch in exp["architectures"]:
            base_model_path = _find_model(task["folder"], entries, arch, weights_fn)
            if base_model_path is None:
                print(f"WARNING: base model for {arch} not found in {task_name}. Skipping.")
                continue

            exp_id = f"{task_name}_{arch}"
            sampling_common = dict(architecture=arch, num_classes=task["classes"],
                                   base_model_path=base_model_path, data_path=task["data_path"],
                                   labels=task["labels"], image_shape=img_shape,
                                   batch_size=exp["batch_size_sampling"], lr=exp["lr_sampling"],
                                   output_root=sampling_out, **common)

            for method in exp["methods"]:
                s_cfg = None
                weight_paths = [base_model_path]
                num_samples = 1

                if method == "SGLD":
                    num_samples = n["sgld"]
                    sid = f"{exp_id}_SGLD_burn{n['sgld_burnin']}_samp{n['sgld']}"
                    weight_paths = [os.path.join(sampling_out, sid, f"sgld_sample_{i}.pth") for i in range(num_samples)]
                    s_cfg = dict(sampling_id=sid, method="SGLD", burnin_steps=n["sgld_burnin"],
                                 sample_interval=n["sgld_interval"], num_samples=num_samples, **sampling_common)

                elif method == "SWAG":
                    num_samples = n["swag"]
                    epochs = n.get("swag_epochs", 10)
                    swag_lr = n.get("swag_lr", 1e-4)
                    spe = n.get("swag_snapshots_per_epoch", 2)
                    sid = f"{exp_id}_SWAG_ep{epochs}_lr{swag_lr:g}_spe{spe}_samp{n['swag']}"
                    weight_paths = [os.path.join(sampling_out, sid, f"swag_sample_{i}.pth") for i in range(num_samples)]
                    s_cfg = dict(sampling_id=sid, method="SWAG", num_samples=num_samples, swag_epochs=epochs,
                                 swag_lr=swag_lr, swag_snapshots_per_epoch=spe,
                                 swag_bn_batches=n.get("swag_bn_batches", 50), **sampling_common)

                elif method == "MCD":
                    num_samples = n["mcd"]

                elif method == "TTA":
                    num_samples = n["tta"]

                elif method == "Ensemble":
                    ens_name, weight_paths = _find_ensemble_members(task["folder"], entries, arch, weights_fn)
                    if ens_name is None:
                        print(f"WARNING: ensemble folder not found for {arch} in {task_name}. Skipping.")
                        continue
                    num_samples = len(weight_paths)
                    if num_samples < 2 and not exp.get("debug"):
                        print(f"ERROR: only {num_samples} model(s) in {ens_name}. Cannot run Ensemble.")
                        continue

                i_cfg = dict(id=exp_id, architecture=arch, num_classes=task["classes"],
                             labels=task["labels"], device=exp["device"],
                             weight_path=[os.path.normpath(p) for p in weight_paths],
                             data_path=task["data_path"], batch_size=exp["batch_size_inference"],
                             image_shape=img_shape, method_list=[method], num_samples=num_samples,
                             prediction_dir=os.path.normpath(paths["predictions_dir"]), **common)

                if s_cfg:
                    with open(os.path.join(sampling_dir, f"{exp_id}_{method}_sampling.json"), "w") as f:
                        json.dump([s_cfg], f, indent=4)
                    total_files += 1

                with open(os.path.join(inference_dir, f"{exp_id}_{method}_inference.json"), "w") as f:
                    json.dump([i_cfg], f, indent=4)
                total_files += 1

    print(f"\nCreated {total_files} config files in: {output_dir}")
    return output_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", default="configs/default.yaml")
    args = parser.parse_args(argv)
    generate_configs(load_settings(args.settings))


if __name__ == "__main__":
    main()
