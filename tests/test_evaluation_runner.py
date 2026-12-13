"""Small CPU-only checks for public evaluation bookkeeping."""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

from low_variance_channel_reweighting.evaluation.exact_pixel_metrics import (
    evaluate_exact_pixel_arrays,
)


def test_five_exact_pixel_metrics(tmp_path):
    truth = np.array([[0, 0], [1, 1]], dtype=np.uint8)
    score = np.array([[0.1, 0.2], [0.8, 0.9]], dtype=np.float32)
    values, details = evaluate_exact_pixel_arrays(truth, score, tmp_path, chunk_pixels=4)
    assert set(values) == {"pixel_ap", "pixel_f1", "pixel_precision",
                           "pixel_recall", "pixel_fn_rate"}
    assert values == {"pixel_ap": 1.0, "pixel_f1": 1.0,
                      "pixel_precision": 1.0, "pixel_recall": 1.0,
                      "pixel_fn_rate": 0.0}
    assert details["threshold"] == float(score[1, 0])


def test_dataset_paths_resolve_from_config(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_evaluation.py"
    spec = spec_from_file_location("public_evaluation_launcher", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    config = tmp_path / "datasets.json"
    config.write_text(json.dumps({"MIIC_AD": "data/MIIC_AD"}), encoding="utf-8")
    assert module.load_roots(config) == {"MIIC_AD": (tmp_path / "data/MIIC_AD").resolve()}


def test_summary_uses_only_completed_dataset_results(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_evaluation.py"
    spec = spec_from_file_location("public_evaluation_launcher", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [{"Dataset": "MIIC_AD", "Method": method, "Pixel AP": 0.5,
             "F1": 0.5, "Precision": 0.5, "Recall": 0.5, "FNR": 0.5}
            for method in ("Baseline", "Proposed")]
    dataset_dir = tmp_path / "MIIC_AD"
    dataset_dir.mkdir()
    (dataset_dir / "result.json").write_text(
        json.dumps({"status": "PASS", "rows": rows}), encoding="utf-8")
    assert module.completed_rows(tmp_path) == rows
    summary = tmp_path / "summary.csv"
    module.write_rows(summary, module.completed_rows(tmp_path))
    assert summary.read_text(encoding="utf-8").count("MIIC_AD") == 2
