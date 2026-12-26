"""Gather the training runs into models/, picking each model's best seed on validation data.

python collect.py runs
"""
import json
import shutil
import sys
from pathlib import Path

from sentiment.data import LABELS
from sentiment.model import CELLS

DESIGN_NAMES = {"stacked": "Stacked + attention", "single": "Single layer"}


def main(runs_folder):
    models = Path("models")
    runs = [json.loads(path.read_text()) for path in sorted(runs_folder.glob("*-[0-9].json"))]
    for dataset in LABELS:
        (models / dataset).mkdir(parents=True, exist_ok=True)
        shutil.copy(runs_folder / f"{dataset}-vocabulary.json", models / dataset / "vocabulary.json")
        for cell in CELLS:
            seeds = [
                run for run in runs
                if (run["dataset"], run["cell"], run["design"]) == (dataset, cell, "stacked")
            ]
            best = max(seeds, key=lambda run: run["validation_macro_f1"])
            name = f"{dataset}-{cell}-stacked-{best['seed']}.weights.h5"
            shutil.copy(runs_folder / name, models / dataset / f"{cell}.weights.h5")
    study = [
        {
            "dataset": run["dataset"],
            "Model": run["cell"],
            "Design": DESIGN_NAMES[run["design"]],
            "Seed": run["seed"],
            "Accuracy": run["test_accuracy"],
            "Macro F1": run["test_macro_f1"],
        }
        for cell in CELLS for design in DESIGN_NAMES for run in runs
        if (run["cell"], run["design"]) == (cell, design)
    ]
    (models / "study.json").write_text(json.dumps(study, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
