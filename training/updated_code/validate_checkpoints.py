#!/usr/bin/env python3
"""
Evaluate LEAP-VO checkpoints on a held-out validation dataset.

Iterates over all saved checkpoints in a directory, runs forward + loss
on the validation set, and writes per-checkpoint metrics to a CSV.

Usage:
    python validate_checkpoints.py \
        --checkpoint_dir checkpoints_bce/bce_fresh \
        --val_dataset_root validation_dataset \
        --output_csv val_results/val_losses_bce.csv \
        --loss_vis bce --loss_dyn bce \
        --val_max_batches 64 --checkpoint_stride 5
"""

import argparse
import csv
import logging
import re
import sys
import time
from pathlib import Path

import torch
from types import SimpleNamespace

SCRIPT_DIR = Path(__file__).resolve().parent
LEAP_SRC = SCRIPT_DIR / "main"
sys.path.insert(0, str(LEAP_SRC))
sys.path.insert(0, str(SCRIPT_DIR))

from train import build_leap_cfg, run_validation, collate_fn  # noqa: E402
from dataloader import LeapKubricDataset  # noqa: E402
from leap.leap_kernel import LeapKernel  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
)


def discover_checkpoints(ckpt_dir, stride=1, step_range=None):
    ckpt_dir = Path(ckpt_dir)
    pattern = re.compile(r"^leap_(\d{6})\.pth$")
    found = []
    for p in sorted(ckpt_dir.glob("leap_*.pth")):
        m = pattern.match(p.name)
        if not m:
            continue
        step = int(m.group(1))
        if step_range and (step < step_range[0] or step > step_range[1]):
            continue
        found.append((step, p))

    found.sort(key=lambda x: x[0])

    if stride > 1:
        found = found[::stride]

    return found


def load_completed_steps(csv_path):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return set()
    done = set()
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            done.add(int(row["step"]))
    return done


def build_eval_args(cli_args):
    return SimpleNamespace(
        window_size=cli_args.window_size,
        train_iters=cli_args.train_iters,
        w1=cli_args.w1,
        w2=cli_args.w2,
        w3=cli_args.w3,
        loss_vis=cli_args.loss_vis,
        loss_dyn=cli_args.loss_dyn,
        gce_q=cli_args.gce_q,
        trunc_frac=cli_args.trunc_frac,
        num_tracks=cli_args.num_tracks,
        num_anchors=cli_args.num_anchors,
    )


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Device: {device}")

    checkpoints = discover_checkpoints(
        args.checkpoint_dir, args.checkpoint_stride, args.step_range
    )
    logging.info(f"Found {len(checkpoints)} checkpoints in {args.checkpoint_dir}")
    if not checkpoints:
        logging.error("No checkpoints found. Exiting.")
        return

    done_steps = load_completed_steps(args.output_csv)
    remaining = [(s, p) for s, p in checkpoints if s not in done_steps]
    logging.info(f"Already evaluated: {len(done_steps)}, remaining: {len(remaining)}")
    if not remaining:
        logging.info("All checkpoints already evaluated. Nothing to do.")
        return

    eval_args = build_eval_args(args)
    cfg = build_leap_cfg(eval_args)
    model = LeapKernel(cfg)
    model = model.to(device)
    model.eval()
    logging.info("Model created.")

    val_dataset = LeapKubricDataset(
        data_root=args.val_dataset_root,
        num_tracks=args.num_tracks,
        augment=False,
        seed=args.seed,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=False,
    )
    logging.info(f"Validation dataset: {len(val_dataset)} sequences")

    csv_path = Path(args.output_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    csv_file = open(csv_path, "a", newline="")
    writer = csv.writer(csv_file)
    if write_header:
        writer.writerow(["step", "loss_total", "loss_main", "loss_vis", "loss_dyn",
                         "n_batches", "n_skip"])
        csv_file.flush()

    total_ckpts = len(remaining)
    for idx, (step, ckpt_path) in enumerate(remaining):
        t0 = time.time()

        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        model.to(device)

        results = run_validation(
            model, val_loader, eval_args, device, max_batches=args.val_max_batches
        )

        elapsed = time.time() - t0
        writer.writerow([
            step,
            f"{results['total']:.6f}",
            f"{results['main']:.6f}",
            f"{results['vis']:.6f}",
            f"{results['dyn']:.6f}",
            results["n_batches"],
            results["n_skip"],
        ])
        csv_file.flush()

        logging.info(
            f"[{idx + 1}/{total_ckpts}] step={step:>6d}  "
            f"total={results['total']:.4f}  main={results['main']:.4f}  "
            f"vis={results['vis']:.4f}  dyn={results['dyn']:.4f}  "
            f"ok={results['n_batches']}  skip={results['n_skip']}  "
            f"time={elapsed:.1f}s"
        )

        torch.cuda.empty_cache()

    csv_file.close()
    logging.info(f"Done. Results saved to {args.output_csv}")


def parse_args():
    p = argparse.ArgumentParser(description="Validate LEAP-VO checkpoints")

    p.add_argument("--checkpoint_dir", required=True,
                   help="Directory containing leap_XXXXXX.pth files")
    p.add_argument("--val_dataset_root", required=True,
                   help="Path to validation dataset")
    p.add_argument("--output_csv", required=True,
                   help="Output CSV path")

    p.add_argument("--loss_vis", default="bce", choices=["bce", "gce", "trunc_gce"])
    p.add_argument("--loss_dyn", default="bce", choices=["bce", "gce", "trunc_gce"])
    p.add_argument("--gce_q", type=float, default=0.7)
    p.add_argument("--trunc_frac", type=float, default=0.7)

    p.add_argument("--w1", type=float, default=1.0)
    p.add_argument("--w2", type=float, default=0.5)
    p.add_argument("--w3", type=float, default=0.5)

    p.add_argument("--val_max_batches", type=int, default=64)
    p.add_argument("--checkpoint_stride", type=int, default=1,
                   help="Evaluate every Nth checkpoint (1=all, 5=every 1000 steps)")
    p.add_argument("--step_range", type=int, nargs=2, default=None, metavar=("MIN", "MAX"),
                   help="Only evaluate checkpoints in [MIN, MAX] step range")

    p.add_argument("--window_size", type=int, default=8)
    p.add_argument("--train_iters", type=int, default=4)
    p.add_argument("--num_tracks", type=int, default=128)
    p.add_argument("--num_anchors", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)

    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


if __name__ == "__main__":
    torch.manual_seed(42)
    main()
