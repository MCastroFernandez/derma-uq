"""Find the image behind numbers on the Figure 3 x-axis (or search by image name).

Reads <paper_dir>/figures/Figure3_index_map_<model>.csv, written by make_figures.py.

    python paper/lookup_images.py --settings configs/local.yaml 3 13 14
    python paper/lookup_images.py --settings configs/local.yaml ISIC_6634325
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from uqderma.config import load_settings  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", nargs="+", help="Figure 3 numbers and/or image names")
    parser.add_argument("--settings", default="configs/default.yaml")
    parser.add_argument("--model", default=None, help="Backbone of the figure (default: paper.target_model)")
    args = parser.parse_args(argv)

    settings = load_settings(args.settings)
    model = args.model or settings["paper"]["target_model"]
    path = os.path.join(settings["paths"]["paper_dir"], "figures", f"Figure3_index_map_{model}.csv")
    if not os.path.exists(path):
        sys.exit(f"{path} not found. Run: python paper/make_figures.py --figures 3")
    df = pd.read_csv(path)

    numbers = [int(x) for x in args.items if x.isdigit()]
    names = [x for x in args.items if not x.isdigit()]
    hits = df[df["Index"].isin(numbers) | df["Filename"].isin(names)]
    missing = sorted(set(numbers) - set(hits["Index"])) + sorted(set(names) - set(hits["Filename"]))
    pd.set_option("display.width", 200)
    print(hits.to_string(index=False) if len(hits) else "No match.")
    if missing:
        print(f"\nNot found: {', '.join(map(str, missing))}")


if __name__ == "__main__":
    main()
