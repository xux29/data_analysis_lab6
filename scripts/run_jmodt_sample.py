"""Evaluate JMODT on the prepared real validation sequence 0000 only."""
import os
import argparse
import runpy
import sys
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-detections", action="store_true")
    parser.add_argument("--all-local", action="store_true", help="evaluate all complete local training sequences")
    parser.add_argument("--check", action="store_true", help="list selected sequences without inference")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data_root = root / "data/kitti"
    tag = "sample0000"
    sequences = ["0000"]
    if args.all_local:
        from local_eval_data import discover_local_sequences, prepare_local_eval
        selected = discover_local_sequences()
        if args.check:
            return
        data_root, tag = prepare_local_eval(selected, convert=True)
        sequences = list(selected)
    elif args.check:
        print("Selected sequence: 0000 (154 frames)")
        return
    os.chdir(root / "JMODT")
    sys.path.insert(0, str(root / "JMODT"))
    from jmodt.config import VALID_SEQ_ID
    # Shared list is also imported by the original tracking evaluator.
    VALID_SEQ_ID[:] = sequences
    det_output = "output/sample_det" if tag == "sample0000" else f"output/{tag}_det"
    sys.argv = ["tools/eval.py", "--data_root", str(data_root), "--ckpt", "checkpoints/jmodt.pth",
                "--det_output", det_output, "--output_dir", "output", "--tag", tag]
    if args.reuse_detections:
        samples = (data_root / "tracking_object/ImageSets/val.txt").read_text().split()
        if any(not (Path(det_output) / category / (sample + suffix)).is_file()
               for sample in samples for category, suffix in (("txt", ".txt"), ("feat", ".npy"))):
            raise SystemExit(f"Incomplete cached detections in {det_output}. Run without --reuse-detections.")
        sys.argv.append("--only_tracking")
    runpy.run_path("tools/eval.py", run_name="__main__")
    # Also evaluate with the same modern TrackEval protocol used for BiTrack.
    from run import environment
    dest = root / "JMODT/output/trackeval" / tag / "data"
    dest.mkdir(parents=True, exist_ok=True)
    for seq in sequences:
        shutil.copyfile(root / "JMODT/output" / tag / "val" / (seq + ".txt"), dest / (seq + ".txt"))
    subprocess.run([sys.executable, "TrackEval/scripts/run_kitti.py", "--TIME_PROGRESS", "False",
                    "--PRINT_CONFIG", "False", "--GT_FOLDER", str(data_root / "tracking/training"),
                    "--TRACKERS_FOLDER", "../JMODT/output/trackeval", "--CLASSES_TO_EVAL", "car",
                    "--TRACKERS_TO_EVAL", tag, "--SPLIT_TO_EVAL", "training"],
                   cwd=root / "BiTrack", env=environment(), check=True)


if __name__ == "__main__":
    main()
