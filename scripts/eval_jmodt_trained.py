"""Evaluate a locally trained JMODT checkpoint on the full validation split."""
import argparse
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from run import ROOT, environment


def latest_checkpoint(output, mode):
    runs = sorted(output.glob(f"train_{mode}_*"), reverse=True)
    for run in runs:
        checkpoints = []
        for path in (run / "ckpt").glob("checkpoint_epoch_*.pth"):
            match = re.fullmatch(r"checkpoint_epoch_(\d+)\.pth", path.name)
            if match and path.is_file() and path.stat().st_size:
                checkpoints.append((int(match[1]), path))
        if checkpoints:
            return max(checkpoints)[1]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["finetune", "joint"], required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--check", action="store_true", help="print the evaluation command only")
    args = parser.parse_args()

    jmodt = ROOT / "JMODT"
    output = jmodt / "output"
    checkpoint = args.checkpoint.resolve() if args.checkpoint else latest_checkpoint(output, args.mode)
    if checkpoint is None:
        print(f"No {args.mode} epoch checkpoint found. Run the corresponding training option first.")
        return 2
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        print(f"Missing or empty checkpoint: {checkpoint}")
        return 2
    data = ROOT / "data/kitti_train"
    split = data / "tracking_object/ImageSets/val.txt"
    if not split.is_file() or not split.read_text().strip():
        print(f"Missing validation split: {split}. Run option 3 to prepare it.")
        return 2

    result = output / f"eval_{args.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    command = [
        sys.executable, "tools/eval.py", "--data_root", str(data), "--ckpt", str(checkpoint),
        "--det_output", str(result / "det"), "--output_dir", str(result), "--tag", "trained",
    ]
    print("Checkpoint:", checkpoint, flush=True)
    print("Command:", subprocess.list2cmdline(command), flush=True)
    if args.check:
        return 0
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    nonfinite = [
        key for key, tensor in state["model_state"].items()
        if tensor.is_floating_point() and not torch.isfinite(tensor).all()
    ]
    if nonfinite:
        print(f"Checkpoint contains {len(nonfinite)} tensors with NaN or Inf.")
        print(f"First affected tensor: {nonfinite[0]}")
        return 2
    del state
    return subprocess.call(command, cwd=jmodt, env=environment())


if __name__ == "__main__":
    raise SystemExit(main())
