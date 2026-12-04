"""Experiment configuration objects and loading of the YAML settings file."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import yaml


@dataclass
class ExperimentConfig:
    """One inference experiment (one task x architecture x method).

    Instances are built from the JSON files written by ``scripts/generate_configs.py``.
    """

    id: str
    architecture: str
    num_classes: int
    labels: Dict[str, int]  # class name -> index, e.g. {"B": 0, "M": 1}
    device: str
    dropout_rate: float
    weight_path: Union[str, List[str]]  # one checkpoint, or one per ensemble member / posterior sample
    data_path: str
    batch_size: int
    image_shape: Tuple[int, int]
    method_list: List[str]
    num_samples: int
    learning_rate: float = 0.001
    n_layers: int = 2
    verbose: bool = False
    random_seed: int = 1
    downloaded: bool = True


def load_settings(path: Union[str, Path]) -> dict:
    """Load the YAML settings file (see ``configs/default.yaml``)."""
    with open(path, "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    # Derived output folders, all under results_dir
    paths = settings["paths"]
    results = Path(paths["results_dir"])
    paths.setdefault("sampling_dir", str(results / "sampled_weights"))
    paths.setdefault("predictions_dir", str(results / "predictions"))
    paths.setdefault("configs_dir", str(results / "pipeline_configs"))
    paths.setdefault("evaluation_dir", str(results / "final_expert_results"))
    paths.setdefault("summary_dir", str(results / "Summarized_Tables"))
    paths.setdefault("logs_dir", str(results / "pipeline_logs"))
    paths.setdefault("expert_data_file", str(results / "clinical_expert_data.csv"))
    paths.setdefault("paper_dir", str(results / "paper_data"))

    # Settings for the paper figures and tables (paper/ folder)
    paper = settings.setdefault("paper", {})
    paper.setdefault("panel_method", "conf_weighted")
    paper.setdefault("difficulty_method", "coverage")
    paper.setdefault("coverage", 0.70)
    paper.setdefault("target_model", "DN-201")
    paper.setdefault("fig3_font_scale", 1.0)
    paper.setdefault("fig3_size", [18, 8.5])
    return settings
