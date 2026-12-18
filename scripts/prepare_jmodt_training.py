"""Convert complete KITTI training sequences into an isolated JMODT dataset."""
import json
import sys
from pathlib import Path

from prepare_jmodt_sample import link
from run import ROOT

sys.path.insert(0, str(ROOT / "JMODT"))
from jmodt.config import TRAIN_SEQ_ID, VALID_SEQ_ID, SMALL_VAL_SEQ_ID

MISSING_LIDAR = {"0001": {"000177", "000178", "000179", "000180"}}


def main():
    source = ROOT / "data/kitti/tracking/training"
    target = ROOT / "data/kitti_train/tracking_object/training"
    sequences = [f"{i:04d}" for i in range(21)]
    sequence_frames = {}
    # Check everything before writing conversion outputs.
    for seq in sequences:
        frames = sorted((source / "velodyne" / seq).glob("*.bin"))
        images = sorted((source / "image_02" / seq).glob("*.png"))
        lidar_ids = {p.stem for p in frames}
        image_ids = {p.stem for p in images}
        missing = image_ids - lidar_ids
        if not frames or lidar_ids - image_ids or missing - MISSING_LIDAR.get(seq, set()):
            raise SystemExit(f"Missing or mismatched raw sequence {seq}. Run prepare_data.py --scope training first.")
        if missing:
            print(f"Skipping frames without LiDAR in {seq}: {', '.join(sorted(missing))}", flush=True)
        for category in ("calib", "label_02"):
            if not (source / category / f"{seq}.txt").is_file():
                raise SystemExit(f"Missing {category}/{seq}.txt")
        sequence_frames[seq] = frames
    sample_id, identities = 0, {}
    mappings, sequence_samples = [], {}
    for seq, frames in sequence_frames.items():
        labels = {}
        for line in (source / "label_02" / f"{seq}.txt").read_text().splitlines():
            parts = line.split()
            tid = int(parts[1])
            if tid != -1:
                tid = identities.setdefault((seq, tid), len(identities) + 1)
            labels.setdefault(int(parts[0]), []).append(" ".join(parts[2:] + [str(tid)]) + "\n")
        sequence_samples[seq] = []
        for frame in frames:
            sample = f"{sample_id:06d}"
            link(frame, target / "velodyne" / f"{sample}.bin")
            link(source / "image_02" / seq / f"{frame.stem}.png", target / "image_2" / f"{sample}.png")
            link(source / "calib" / f"{seq}.txt", target / "calib" / f"{sample}.txt")
            label = target / "label_2" / f"{sample}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("".join(labels.get(int(frame.stem), [])))
            mappings.append(f"{sample} {seq} {frame.stem}\n")
            sequence_samples[seq].append(sample)
            sample_id += 1
        # Original tracking evaluator reads raw GT labels, not converted labels.
        link(source / "label_02" / f"{seq}.txt",
             ROOT / "data/kitti_train/tracking/training/label_02" / f"{seq}.txt")
        print(f"Prepared {seq}: {len(frames)} frames", flush=True)
    (target / "sample2frame.txt").write_text("".join(mappings))
    (target / "seq2sample.txt").write_text("".join(
        f"{seq} {' '.join(samples)}\n" for seq, samples in sequence_samples.items()))
    split_dir = target.parent / "ImageSets"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, seqs in (("train", TRAIN_SEQ_ID), ("small_val", SMALL_VAL_SEQ_ID)):
        pairs = [f"{a} {b}\n" for seq in seqs
                 for a, b, left, right in zip(
                     sequence_samples[seq], sequence_samples[seq][1:],
                     sequence_frames[seq], sequence_frames[seq][1:])
                 if int(right.stem) == int(left.stem) + 1]
        (split_dir / f"{name}.txt").write_text("".join(pairs))
    (split_dir / "val.txt").write_text("".join(
        f"{sample}\n" for seq in VALID_SEQ_ID for sample in sequence_samples[seq]))
    manifest = {"frames": sample_id, "train_sequences": TRAIN_SEQ_ID,
                "validation_sequences": VALID_SEQ_ID, "small_validation_sequences": SMALL_VAL_SEQ_ID}
    (target.parent / "conversion.json").write_text(json.dumps(manifest, indent=2))
    print(f"Ready: {target.parent}. Training and validation remain separate.")


if __name__ == "__main__":
    main()
