#!/usr/bin/env python3
"""
Find the status and run_id of every eval-box finetuning job, so stalled jobs can be resumed
with box_resume.py.

The input CSV has the columns box and checkpoint_run_id; other columns are passed through.
status is DONE, TRAINING_IN_PROGRESS (resumable), CRASHED_NO_CHECKPOINT or NOT_SUBMITTED.

Usage:
    python asparagus/scripts/box/box_status.py --input checkpoints.csv --output status.csv
"""

import argparse
import csv
import hydra
import os
import random
import re
from asparagus.functional.versioning import generate_unused_run_id
from asparagus.modules.hydra.plugins.searchpath_plugins import (
    EvalBoxesSearchpathPlugin,
    FinetuneSearchpathPlugin,
)
from asparagus.paths import get_config_path, get_models_path
from hydra import compose
from hydra.core.plugins import Plugins
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("random", lambda lo, hi: random.randint(lo, hi))
OmegaConf.register_new_resolver(
    "version",
    lambda resume_training, run_dir: generate_unused_run_id(resume_training=resume_training, run_dir=run_dir),
    use_cache=True,
)
Plugins.instance().register(EvalBoxesSearchpathPlugin)
Plugins.instance().register(FinetuneSearchpathPlugin)


def index_run_id_dirs(models_path):
    """Every run_id=<n> directory under models_path, from a single walk."""
    paths = []
    for dirpath, _dirnames, _filenames in os.walk(models_path):
        if re.search(r"run_id=(\d+)$", os.path.basename(dirpath)):
            paths.append(dirpath)
    return paths


def resolve_hardware(hardware_name):
    return compose(config_name="hardware/" + hardware_name, overrides=[])["hardware"]


def collect_expected_tasks(cfg):
    """(task config, hardware) for every task of the box config."""
    tasks = []
    for kind in ("segmentation_tasks", "classification_tasks", "regression_tasks"):
        entries = cfg.get(kind)
        if not entries:
            continue
        for entry in entries:
            hardware_name = entry.get("hardware", cfg.default_hardware)
            tasks.append((entry["task"], hardware_name))
    return tasks


def classify(path):
    has_predictions = os.path.isdir(os.path.join(path, "predictions"))
    if has_predictions:
        return "DONE"
    ckpt_dir = os.path.join(path, "checkpoints")
    if os.path.isdir(ckpt_dir):
        return "TRAINING_IN_PROGRESS"
    return "CRASHED_NO_CHECKPOINT"


def match_task_folds(run_id_dirs, checkpoint_run_id, load_checkpoint_name, expected_task_names):
    """Run dirs by (task config, fold), matched on stem= and leaf= like eval_box.collect_results."""
    stem_marker = f"stem={checkpoint_run_id}_{load_checkpoint_name}"
    matches = {}
    for path in run_id_dirs:
        if stem_marker not in path:
            continue
        config_m = re.search(r"/leaf=(\S+)__clargs", path)
        if not config_m or config_m.group(1) not in expected_task_names:
            continue
        fold_m = re.search(r"__fold=(\d+)", path)
        run_id_m = re.search(r"run_id=(\d+)$", path)
        if not (fold_m and run_id_m):
            continue
        matches[(config_m.group(1), int(fold_m.group(1)))] = (run_id_m.group(1), path)
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="CSV with columns: box, checkpoint_run_id, [...passthrough]")
    parser.add_argument("--output", required=True, help="Where to write the status manifest CSV")
    args = parser.parse_args()

    with open(args.input, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"No rows found in {args.input}")
    passthrough_cols = [c for c in rows[0].keys() if c not in ("box", "checkpoint_run_id")]

    models_path = get_models_path()
    print(f"Indexing run_id directories under {models_path} ...")
    run_id_dirs = index_run_id_dirs(models_path)
    print(f"Indexed {len(run_id_dirs)} run_id directories.")

    out_rows = []
    with hydra.initialize_config_dir(config_dir=get_config_path(), version_base="1.2"):
        for row in rows:
            box = row["box"]
            checkpoint_run_id = row["checkpoint_run_id"]
            cfg = compose(config_name=box, overrides=[f"checkpoint_run_id={checkpoint_run_id}"])
            load_checkpoint_name = cfg.load_checkpoint_name
            folds = list(cfg.folds)
            expected_tasks = collect_expected_tasks(cfg)
            expected_task_names = [t for t, _ in expected_tasks]

            matches = match_task_folds(run_id_dirs, checkpoint_run_id, load_checkpoint_name, expected_task_names)

            for task_name, hardware_name in expected_tasks:
                hw = resolve_hardware(hardware_name)
                for fold in folds:
                    key = (task_name, int(fold))
                    passthrough = {c: row.get(c, "") for c in passthrough_cols}
                    if key in matches:
                        run_id, path = matches[key]
                        status = classify(path)
                        model_dir = path
                        root_m = re.search(r"root=(.+?)__stem=", path)
                        resolved_root = root_m.group(1) if root_m else ""
                    else:
                        run_id, status, model_dir, resolved_root = "", "NOT_SUBMITTED", "", ""
                    out_rows.append(
                        {
                            **passthrough,
                            "box": box,
                            "checkpoint_run_id": checkpoint_run_id,
                            "task_config": task_name,
                            "fold": fold,
                            "hardware": hardware_name,
                            "num_workers": hw.num_workers,
                            "num_devices": hw.num_devices,
                            "load_checkpoint_name": load_checkpoint_name,
                            "status": status,
                            "run_id": run_id,
                            "model_dir": model_dir,
                            "resolved_root": resolved_root,
                        }
                    )

    fieldnames = passthrough_cols + [
        "box",
        "checkpoint_run_id",
        "task_config",
        "fold",
        "hardware",
        "num_workers",
        "num_devices",
        "load_checkpoint_name",
        "status",
        "run_id",
        "model_dir",
        "resolved_root",
    ]
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    counts = {}
    for r in out_rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"Wrote {len(out_rows)} rows to {args.output}")
    for status, n in sorted(counts.items()):
        print(f"  {status}: {n}")


if __name__ == "__main__":
    main()
