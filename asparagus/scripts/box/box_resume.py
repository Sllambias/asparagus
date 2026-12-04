#!/usr/bin/env python3
"""
Resubmit eval-box finetuning jobs from a box_status.py manifest. run_id= is pinned so the job
writes to its old run dir and resumes from checkpoints/last.ckpt.

Usage:
    python asparagus/scripts/box/box_resume.py --input status.csv --walltime 1-00:00:00            # dry run
    python asparagus/scripts/box/box_resume.py --input status.csv --walltime 1-00:00:00 --submit
"""

import argparse
import csv
import os
from asparagus.functional.scheduling import get_scheduler, submit_jobs
from types import SimpleNamespace


def build_command(row):
    # resolved_root, not box: the original root= may or may not end in ".yaml"
    return (
        f"asp_finetune_seg --config-name={row['task_config']} "
        f"checkpoint_run_id={row['checkpoint_run_id']} "
        f"load_checkpoint_name={row['load_checkpoint_name']} "
        f"data.fold={row['fold']} "
        f"root={row['resolved_root']} "
        f"run_id={row['run_id']} "
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Status manifest CSV produced by box_status.py")
    parser.add_argument(
        "--status",
        default="TRAINING_IN_PROGRESS",
        help="Only resubmit rows with this status (default: TRAINING_IN_PROGRESS)",
    )
    parser.add_argument("--walltime", required=True, help="Slurm --time of each job, e.g. 1-00:00:00")
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Actually submit the jobs. Without this flag, only prints what would run.",
    )
    args = parser.parse_args()

    with open(args.input, newline="") as f:
        rows = list(csv.DictReader(f))

    selected = [r for r in rows if r["status"] == args.status]
    skipped_by_status = {}
    for r in rows:
        if r["status"] != args.status:
            skipped_by_status[r["status"]] = skipped_by_status.get(r["status"], 0) + 1

    if not selected:
        print(f"No rows with status={args.status} in {args.input}. Nothing to do.")
        return

    missing_run_id = [r for r in selected if not r.get("run_id")]
    if missing_run_id:
        raise SystemExit(f"{len(missing_run_id)} row(s) with status={args.status} have no run_id")

    missing_root = [r for r in selected if not r.get("resolved_root")]
    if missing_root:
        raise SystemExit(f"{len(missing_root)} row(s) with status={args.status} have no resolved_root")

    jobs = []
    for row in selected:
        cmd = build_command(row)
        hardware_cfg = SimpleNamespace(
            num_workers=int(row["num_workers"]),
            num_devices=int(row.get("num_devices") or 1),
        )
        jobs.append((cmd, hardware_cfg))

    print(f"Selected {len(jobs)} job(s) with status={args.status} to resume:")
    for cmd, _ in jobs:
        print(f"  {cmd}")
    if skipped_by_status:
        print("Skipped (other statuses):")
        for status, n in sorted(skipped_by_status.items()):
            print(f"  {status}: {n}")

    if not args.submit:
        print("\nDry run only -- pass --submit to actually dispatch these jobs.")
        return

    scheduler = get_scheduler("auto")
    env_cmd = os.environ["ASPARAGUS_EVAL_BOX_ENV_CMD"]
    print(f"\nSubmitting via scheduler={scheduler} ...")
    submit_jobs(jobs, scheduler, env_cmd, args.walltime)


if __name__ == "__main__":
    main()
