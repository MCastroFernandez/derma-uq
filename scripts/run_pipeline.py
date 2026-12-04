"""Run the full pipeline: sampling -> inference -> evaluation (-> summary).

All steps run in the same Python process (avoids CUDA locking issues with
subprocesses on Windows). Uses the latest ``generated_configs_*`` folder unless
``--config_dir`` is given.

    python scripts/generate_configs.py --settings configs/default.yaml
    python scripts/run_pipeline.py --settings configs/default.yaml --test_context first_run
"""

import argparse
import glob
import os
import shutil
import sys
import traceback
from datetime import datetime

# Make sibling scripts importable when run as `python scripts/run_pipeline.py`
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evaluate  # noqa: E402
import run_inference  # noqa: E402
import run_sampling  # noqa: E402
import summarize_results  # noqa: E402

from uqderma.config import load_settings  # noqa: E402

os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUNBUFFERED"] = "1"


def _log(log_file, text):
    print(text)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(text + "\n")


def run_step(fn, name, args, log_file):
    _log(log_file, f"\n{'=' * 70}\nRUNNING: {name} {' '.join(args)}\n{'=' * 70}")
    try:
        fn(args)
    except Exception:
        _log(log_file, f"\nFATAL ERROR in {name}:\n{traceback.format_exc()}")
        sys.exit(1)


def get_latest_config_dir(configs_root):
    folders = [f for f in glob.glob(os.path.join(configs_root, "generated_configs_*")) if os.path.isdir(f)]
    return max(folders, key=os.path.getctime) if folders else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", default="configs/default.yaml")
    parser.add_argument("--config_dir", default=None)
    parser.add_argument("--test_context", default="standard_run", help="Label used in the log folder name")
    parser.add_argument("--output_mode", choices=["raw", "calibrated", "both"], default="raw",
                        help="Inference mode; 'calibrated'/'both' also loads the validation split")
    parser.add_argument("--skip_summary", action="store_true")
    args = parser.parse_args(argv)

    settings = load_settings(args.settings)
    paths = settings["paths"]
    expert_file = paths["expert_data_file"]
    if not os.path.exists(expert_file):
        print(f"ERROR: expert data '{expert_file}' not found. Cannot run expert comparison.")
        sys.exit(1)

    config_dir = args.config_dir or get_latest_config_dir(paths["configs_dir"])
    if config_dir is None:
        print("ERROR: no 'generated_configs_*' folder found. Run scripts/generate_configs.py first.")
        sys.exit(1)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(paths["logs_dir"], f"run_{timestamp}_{args.test_context.replace(' ', '_')}")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "master_pipeline.log")
    with open(log_file, "w", encoding="utf-8") as f:
        f.write(f"Pipeline run: {timestamp}\nTest context: {args.test_context}\n"
                f"Config dir: {config_dir}\n" + "-" * 50 + "\n")
    # Keep a record of exactly which settings produced this run
    shutil.copy(args.settings, os.path.join(log_dir, "settings.yaml"))
    print(f"USING CONFIG DIRECTORY: {config_dir}\nLOGGING TO: {log_dir}")

    sampling_cfgs = sorted(glob.glob(os.path.join(config_dir, "sampling", "*.json")))
    inference_cfgs = sorted(glob.glob(os.path.join(config_dir, "inference", "*.json")))

    for cfg in sampling_cfgs:
        run_step(run_sampling.main, "run_sampling", ["--config", cfg], log_file)

    inf_extra = ["--output_mode", args.output_mode]
    if args.output_mode != "raw":
        inf_extra.append("--use_val")
    for cfg in inference_cfgs:
        run_step(run_inference.main, "run_inference", ["--config", cfg] + inf_extra, log_file)

    for cfg in inference_cfgs:
        run_step(evaluate.main, "evaluate",
                 ["--config", cfg, "--outdir", paths["evaluation_dir"], "--expert", expert_file,
                  "--panel_method", settings["paper"]["panel_method"]], log_file)

    if not args.skip_summary:
        run_step(summarize_results.cli, "summarize_results",
                 ["--input", paths["evaluation_dir"], "--output", paths["summary_dir"]], log_file)

    _log(log_file, f"\nPIPELINE COMPLETE. Results in '{paths['evaluation_dir']}', logs in '{log_dir}'.")


if __name__ == "__main__":
    main()
