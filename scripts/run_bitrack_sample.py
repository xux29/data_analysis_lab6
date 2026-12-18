"""Run the real sequence 0000 BiTrack pipeline with local.ini."""
import argparse
from configparser import ConfigParser
import subprocess
import sys
from pathlib import Path

from run import ROOT, environment
from prepare_jmodt_sample import link


def prepare_sample(reuse_inference=False):
    source = ROOT / "data/kitti/tracking/training"
    sample_root = ROOT / "data/bitrack_sample/tracking"
    target = sample_root / "training"
    expected = {f"{i:06d}" for i in range(154)}
    for category, suffix in (("image_02", ".png"), ("velodyne", ".bin")):
        folder = source / category / "0000"
        if {p.stem for p in folder.glob(f"*{suffix}")} != expected or any(folder.glob("*.part")):
            raise SystemExit(f"Sequence 0000 is incomplete: {folder}. Other sequences are not required.")
    for category in ("calib", "label_02"):
        if not (source / category / "0000.txt").is_file():
            raise SystemExit(f"Missing {category}/0000.txt")
    for category, suffix in (("image_02", ".png"), ("velodyne", ".bin")):
        for frame in sorted(expected):
            link(source / category / "0000" / (frame + suffix),
                 target / category / "0000" / (frame + suffix))
    for category in ("calib", "label_02"):
        link(source / category / "0000.txt", target / category / "0000.txt")
    (target / "evaluate_tracking.seqmap.training").write_text("0000 empty 000000 000154\n")
    config = ConfigParser()
    config.read(ROOT / "BiTrack/configs/voxel/local.ini", encoding="utf-8-sig")
    config["data"]["root_dir"] = sample_root.as_posix()
    if reuse_inference:
        for category, model, suffix in (("det3d_out", config["detection"]["det3d_name"], ".txt"),
                                        ("seg_out", config["detection"]["seg_name"], ".png")):
            dest = target / category / model / "0000"
            if {p.stem for p in dest.glob(f"*{suffix}")} == expected:
                continue
            existing = source / category / model / "0000"
            if {p.stem for p in existing.glob(f"*{suffix}")} != expected:
                raise SystemExit(f"No complete cached inference for 0000: {existing}. Run without --reuse-inference.")
            for frame in sorted(expected):
                link(existing / (frame + suffix), dest / (frame + suffix))
    logs = ROOT / "artifacts"
    logs.mkdir(exist_ok=True)
    config_path = logs / "bitrack-sample0000.ini"
    with config_path.open("w", encoding="utf-8") as output:
        config.write(output)
    return sample_root, str(config_path)


def check_input_data(data):
    image_root, lidar_root = data / "image_02", data / "velodyne"
    sequences = sorted({p.name for root in (image_root, lidar_root)
                        for p in root.glob("*") if p.is_dir()})
    if not sequences:
        raise SystemExit("No KITTI data found. Prepare the data before inference.")
    problems = []
    for seq in sequences:
        images = {p.stem for p in (image_root / seq).glob("*.png")}
        lidar = {p.stem for p in (lidar_root / seq).glob("*.bin")}
        partial = any((image_root / seq).glob("*.part")) or any((lidar_root / seq).glob("*.part"))
        if partial or not images or images != lidar:
            problems.append(f"{seq}: {len(images)} images, {len(lidar)} LiDAR frames, temporary files={partial}")
    seqmap = data / "evaluate_tracking.seqmap.training"
    mapped = {line.split()[0]: int(line.split()[-1]) for line in seqmap.read_text().splitlines() if line.strip()} if seqmap.exists() else {}
    if set(mapped) != set(sequences):
        problems.append("The sequence map does not match the downloaded sequences.")
    for seq, count in mapped.items():
        if len(list((image_root / seq).glob("*.png"))) != count:
            problems.append(f"{seq}: sequence map expects {count} frames.")
    if problems:
        raise SystemExit("KITTI download is incomplete or still running. No inference started.\n"
                         + "\n".join(problems)
                         + "\nWait for the download to finish. If interrupted, rerun: "
                         + "python scripts/prepare_data.py --scope training")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-inference", action="store_true")
    parser.add_argument("--all-local", action="store_true", help="evaluate all complete local training sequences")
    parser.add_argument("--check", action="store_true", help="list selected sequences without inference")
    args = parser.parse_args()
    tag = "sample0000"
    if args.all_local:
        from local_eval_data import discover_local_sequences, prepare_local_eval
        selected = discover_local_sequences()
        if args.check:
            return
        eval_root, tag = prepare_local_eval(selected)
        sample_root = eval_root / "tracking"
        cfg = ConfigParser()
        cfg.read(ROOT / "BiTrack/configs/voxel/local.ini", encoding="utf-8-sig")
        cfg["data"]["root_dir"] = sample_root.as_posix()
        config_path = ROOT / "artifacts" / f"bitrack-{tag}.ini"
        config_path.parent.mkdir(exist_ok=True)
        with config_path.open("w", encoding="utf-8") as output:
            cfg.write(output)
        config = str(config_path)
        if args.reuse_inference:
            for seq, count in selected.items():
                for category, model, suffix in (("det3d_out", cfg["detection"]["det3d_name"], ".txt"), ("seg_out", cfg["detection"]["seg_name"], ".png")):
                    folder = sample_root / "training" / category / model / seq
                    if {p.stem for p in folder.glob(f"*{suffix}")} != {f"{i:06d}" for i in range(count)}:
                        raise SystemExit(f"Missing complete cached inference: {folder}. Run without --reuse-inference.")
    else:
        sample_root, config = prepare_sample(args.reuse_inference)
        if args.check:
            print("Selected sequence: 0000 (154 frames)")
            return
    check_input_data(sample_root / "training")
    print(f"Evaluation tag: {tag}; input: {sample_root}", flush=True)
    commands = [("image-shapes", ["data_processing/save_img_shapes.py", config, "training"])]
    if not args.reuse_inference:
        commands += [("detection", ["kitti_3d_detection.py", config, "training", "--inference"]),
                     ("segmentation", ["kitti_2d_mots.py", config, "training"])]
    commands += [
        ("crop", ["data_processing/crop_points.py", config, "training"]),
        ("fusion", ["kitti_2d_3d_det_fusion.py", config, "training"]),
        ("forward", ["kitti_3d_tracking.py", config, tag + "_forward", "training"]),
        ("backward", ["kitti_3d_tracking.py", config, tag + "_backward", "training", "--backward"]),
        ("refinement", ["kitti_trajectory_refinement.py", config, tag + "_final", "training", tag + "_forward", tag + "_backward"]),
        ("evaluation", ["TrackEval/scripts/run_kitti.py", "--TIME_PROGRESS", "False", "--PRINT_CONFIG", "False",
                        "--GT_FOLDER", str(sample_root / "training"), "--TRACKERS_FOLDER", "output/kitti/training",
                        "--CLASSES_TO_EVAL", "car", "--TRACKERS_TO_EVAL", tag + "_final", "--SPLIT_TO_EVAL", "training"]),
    ]
    logs = ROOT / "artifacts"
    logs.mkdir(exist_ok=True)
    for name, command in commands:
        path = logs / f"bitrack-{tag}-{name}.log"
        print(f"Running {name}: {path}", flush=True)
        with path.open("w", encoding="utf-8") as log:
            process = subprocess.run([sys.executable, *command], cwd=ROOT / "BiTrack", env=environment(),
                                     stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            print(path.read_text(encoding="utf-8", errors="replace")[-5000:])
            raise SystemExit(process.returncode)
    print(f"Complete: BiTrack/output/kitti/training/{tag}_final", flush=True)


if __name__ == "__main__":
    main()
