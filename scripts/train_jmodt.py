"""Launch JMODT with the existing workspace environment and explicit training settings."""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from run import ROOT, environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["finetune", "joint"], default="finetune")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "JMODT/checkpoints/jmodt.pth")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--with-validation", action="store_true")
    parser.add_argument("--fp32", action="store_true", help="disable mixed precision")
    parser.add_argument("--check", action="store_true", help="check and print command without training")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs/batch-size must be positive; workers must be nonnegative")
    checkpoint = args.checkpoint.resolve()
    data = ROOT / "data/kitti_train"
    split_dir = data / "tracking_object/ImageSets"
    errors = []
    if not checkpoint.is_file():
        errors.append(f"Missing checkpoint: {checkpoint}")
    elif args.resume:
        import torch
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not state.get("optimizer_state") or not isinstance(state.get("epoch"), int):
            errors.append("Resume requires an epoch checkpoint containing optimizer_state and epoch.")
        elif state["epoch"] >= args.epochs:
            errors.append(f"Checkpoint already reached epoch {state['epoch']}; target epochs must be larger.")
    for name in ["train", "small_val"] if args.with_validation else ["train"]:
        path = split_dir / f"{name}.txt"
        if not path.is_file() or not path.read_text().strip():
            errors.append(f"Missing training split: {path}")
    output = args.output.resolve() if args.output else ROOT / "JMODT/output" / (
        "train_" + args.mode + "_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    command = [sys.executable, "tools/train.py", "--data_root", str(data), "--ckpt", str(checkpoint),
               "--batch_size", str(args.batch_size), "--workers", str(args.workers), "--output_dir", str(output)]
    if args.mode == "finetune":
        command.append("--finetune")
    if args.with_validation:
        command.append("--train_with_eval")
    command += ["--set", "TRAIN.EPOCHS", str(args.epochs), "TRAIN.TMAX", str(args.epochs),
                "TRAIN.RELOAD_OPTIMIZER", str(args.resume)]
    if args.fp32:
        command += ["TRAIN.USE_AMP", "False"]
    print("Interpreter:", sys.executable, flush=True)
    print("Command:", subprocess.list2cmdline(command), flush=True)
    if errors:
        print("\n".join(errors) + "\nPrepare the full training data first; sequence 0000 alone is validation data.", flush=True)
        return 2
    if args.check:
        print("Preflight passed; no training started.")
        return 0
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise SystemExit("Output is not empty; choose a new output directory or use --resume.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "launch.json").write_text(json.dumps({"command": command, "mode": args.mode,
        "resume": args.resume, "warm_start": str(checkpoint)}, indent=2))
    return subprocess.call(command, cwd=ROOT / "JMODT", env=environment())


if __name__ == "__main__":
    raise SystemExit(main())
