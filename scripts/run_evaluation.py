#!/usr/bin/env python3
"""Run the three original seed-0 PatchCore comparisons sequentially."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("MIIC_AD", "GTanoIC_AD", "Real-IAD")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("Dataset", "Method", "Pixel AP", "F1",
                                                      "Precision", "Recall", "FNR"))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def log_excerpt(path: Path) -> str:
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        stream.seek(max(0, stream.tell() - 32768))
        tail = stream.read().decode("utf-8", errors="replace")
    return "\n".join(tail.splitlines()[-80:])[-16000:]


def load_roots(config_path: Path) -> dict:
    config_path = config_path.expanduser().resolve(strict=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("dataset config must be a JSON object")
    roots = {}
    for dataset, value in config.items():
        if dataset not in DATASETS or not isinstance(value, str) or not value.strip():
            raise ValueError(f"invalid dataset root entry: {dataset}")
        path = Path(value).expanduser()
        roots[dataset] = (path if path.is_absolute() else config_path.parent / path).resolve()
    return roots


def completed_rows(output_root: Path) -> list[dict]:
    rows = []
    for dataset in DATASETS:
        path = output_root / dataset / "result.json"
        if path.is_file():
            result = json.loads(path.read_text(encoding="utf-8"))
            dataset_rows = result.get("rows")
            if (result.get("status") != "PASS" or
                    not isinstance(dataset_rows, list) or
                    [row.get("Method") for row in dataset_rows] != ["Baseline", "Proposed"] or
                    any(row.get("Dataset") != dataset for row in dataset_rows)):
                raise ValueError(f"invalid completed dataset result: {path}")
            rows.extend(dataset_rows)
    return rows


def run_one(dataset: str, root: Path, args, output_root: Path, run_id: str) -> dict:
    log_path = output_root / dataset / f"run_seed_0_{run_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, str(ROOT / "scripts" / "evaluate_patchcore.py"),
               "--dataset", dataset, "--data-root", str(root),
               "--gpu", str(args.gpu), "--output-root", str(output_root),
               "--feature-batch-size", str(args.feature_batch_size),
               "--evaluation-batch-size", str(args.evaluation_batch_size)]
    if args.check_only:
        command.append("--check-only")
    started = time.time()
    with log_path.open("x", encoding="utf-8") as log:
        log.write(f"command: {command!r}\nCUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}\n")
        log.flush()
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            exit_code = process.wait()
    entry = {"dataset": dataset, "status": "PASS" if exit_code == 0 else "FAIL",
             "exit_code": exit_code, "duration_seconds": round(time.time() - started, 3),
             "log": str(log_path), "physical_gpu": args.gpu,
             "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
             "torch_device": None if args.check_only else "cuda:0"}
    if exit_code == 0 and not args.check_only:
        result_path = output_root / dataset / "result.json"
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result.get("status") != "PASS" or [row.get("Method") for row in result["rows"]] != ["Baseline", "Proposed"]:
                raise ValueError("incomplete Baseline/Proposed result")
            entry["result"] = str(result_path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            entry.update(status="FAIL", error=f"invalid result artifact: {exc}")
    if entry["status"] != "PASS":
        failure_path = output_root / dataset / f"failure_seed_0_{run_id}.json"
        child_failure = output_root / dataset / "failure.json"
        if child_failure.is_file():
            entry["child_failure"] = str(child_failure)
        entry["error"] = entry.get("error", f"evaluation exited with status {exit_code}; see log")
        entry["error_excerpt"] = log_excerpt(log_path)
        write_json(failure_path, entry)
        entry["failure"] = str(failure_path)
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1, help="physical GPU index (default: 1)")
    parser.add_argument("--dataset", choices=("all",) + DATASETS, default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-config", type=Path, default=ROOT / "configs" / "datasets.local.json")
    parser.add_argument("--data-root", type=Path, help="dataset root for a single dataset")
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--evaluation-batch-size", type=int, default=64)
    parser.add_argument("--check-only", action="store_true", help="validate split files without inference")
    args = parser.parse_args()
    if args.gpu < 0 or args.seed != 0 or args.feature_batch_size < 1 or args.evaluation_batch_size < 1:
        parser.error("GPU index must be nonnegative, seed must be 0, and batch sizes must be positive")
    if args.data_root is not None and args.dataset == "all":
        parser.error("--data-root requires one --dataset; use --data-config for all datasets")
    output_root = ROOT / "results"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    summary_path = output_root / f"run_evaluation_{run_id}.json"
    table_path = output_root / "summary.csv"
    summary = {"status": "RUNNING", "seed": 0, "physical_gpu": args.gpu,
               "dataset_order": list(DATASETS if args.dataset == "all" else (args.dataset,)),
               "check_only": args.check_only, "datasets": [], "table": str(table_path)}
    write_json(summary_path, summary)
    try:
        roots = load_roots(args.data_config) if args.data_root is None else {
            args.dataset: args.data_root.expanduser().resolve()}
        for dataset in summary["dataset_order"]:
            if dataset not in roots:
                raise ValueError(f"missing {dataset} in {args.data_config}")
            print(f"Starting {dataset} on physical GPU {args.gpu} (internal cuda:0)", flush=True)
            entry = run_one(dataset, roots[dataset], args, output_root, run_id)
            summary["datasets"].append(entry)
            if entry["status"] == "PASS" and not args.check_only:
                write_rows(table_path, completed_rows(output_root))
            summary["status"] = "RUNNING" if entry["status"] == "PASS" else "FAIL"
            write_json(summary_path, summary)
            if entry["status"] != "PASS":
                print(f"Stopped at {dataset}; details: {entry['failure']}", file=sys.stderr)
                return 1
        summary["status"] = "PASS"
        write_json(summary_path, summary)
        print(f"Completed: {summary_path}", flush=True)
        return 0
    except BaseException:
        summary.update(status="FAIL", error=traceback.format_exc())
        write_json(summary_path, summary)
        print(summary["error"], file=sys.stderr)
        print(f"Failure details: {summary_path}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
