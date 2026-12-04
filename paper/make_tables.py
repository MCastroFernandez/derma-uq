"""Step 2 of 3 for the paper: write the tables as CSV files to <paper_dir>/tables/.

    ai_performance_{binary,multiclass,combined}.csv   accuracy, F1, kappa vs. panel (paper Table 1)
    ai_calibration_{binary,multiclass,combined}.csv   confidence, ECE, NLL, Brier, rho vs. panel (paper Table 2)
    panel_aggregation.csv      the four expert aggregation rules compared
    panel_alignment.csv        kappa and rho with the panel: experts (full and leave-one-out) vs. models
    ucm_kappa_multiclass.csv   agreement between panel and model UCM states, per class
    ucm_per_class_multiclass.csv   TC/FU/TU/FC (%) per class, panel and every model
    ucm_sk_mel_by_backbone.csv     TC and FC (%) for SK and MEL: panel vs. each backbone (appendix)
    panel_without_E1.csv       panel recomputed without expert E1 (ablation)

Run paper/prepare_data.py first.

    python paper/make_tables.py --settings configs/local.yaml
"""

import argparse
import json
import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from figlib.common import load_grids  # noqa: E402
from figlib.tables import (model_tables, panel_aggregation_table, panel_alignment_table,  # noqa: E402
                           panel_without_expert, ucm_kappa_table, ucm_per_class_table, ucm_sk_mel_summary)
from uqderma.config import load_settings  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", default="configs/default.yaml")
    args = parser.parse_args(argv)

    settings = load_settings(args.settings)
    data_dir = settings["paths"]["paper_dir"]
    tables_dir = os.path.join(data_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    experts = pd.read_csv(os.path.join(data_dir, "experts_with_panel.csv"))
    with open(os.path.join(data_dir, "metrics_summary.json"), "r") as f:
        metrics = json.load(f)

    def save(df, name):
        df.to_csv(os.path.join(tables_dir, name), index=False)
        logger.info(f" -> {name}")

    perf, calib = model_tables(metrics)
    for key, task in (("bin", "binary"), ("multi", "multiclass"), ("comb", "combined")):
        save(perf[key], f"ai_performance_{task}.csv")
        save(calib[key], f"ai_calibration_{task}.csv")

    save(panel_aggregation_table(experts), "panel_aggregation.csv")
    save(panel_alignment_table(metrics), "panel_alignment.csv")

    df_diff, df_corr = load_grids(data_dir, "grid_global_multi.csv", "correctness_multi.csv")
    save(ucm_kappa_table(df_diff, df_corr, experts), "ucm_kappa_multiclass.csv")
    per_class = ucm_per_class_table(df_diff, df_corr, experts)
    save(per_class, "ucm_per_class_multiclass.csv")
    save(ucm_sk_mel_summary(per_class), "ucm_sk_mel_by_backbone.csv")

    save(panel_without_expert(experts, drop="E1", method=settings["paper"]["panel_method"]), "panel_without_E1.csv")
    logger.info(f"Tables saved to {tables_dir}")


if __name__ == "__main__":
    main()
