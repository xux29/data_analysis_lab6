"""Convert sequence 0000 to JMODT validation format without copying image/LiDAR data."""
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/kitti"


def link(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        try:
            os.link(source, dest)
        except OSError:
            shutil.copyfile(source, dest)


def main():
    source = DATA / "tracking/training"
    target = DATA / "tracking_object/training"
    frames = sorted((source / "velodyne/0000").glob("*.bin"))
    if len(frames) != 154:
        raise RuntimeError("Download complete sequence 0000 first (154 frames)")
    labels = {}
    identities = {}
    for line in (source / "label_02/0000.txt").read_text().splitlines():
        parts = line.split()
        identity = int(parts[1])
        if identity != -1:
            identity = identities.setdefault(identity, len(identities) + 1)
        labels.setdefault(int(parts[0]), []).append(" ".join(parts[2:] + [str(identity)]) + "\n")
    for frame in frames:
        sample = frame.stem
        link(frame, target / "velodyne" / frame.name)
        link(source / "image_02/0000" / f"{sample}.png", target / "image_2" / f"{sample}.png")
        link(source / "calib/0000.txt", target / "calib" / f"{sample}.txt")
        dest = target / "label_2" / f"{sample}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("".join(labels.get(int(sample), [])))
    samples = [frame.stem for frame in frames]
    (target / "sample2frame.txt").write_text("".join(f"{s} 0000 {s}\n" for s in samples))
    (target / "seq2sample.txt").write_text("0000 " + " ".join(samples) + "\n")
    splits = DATA / "tracking_object/ImageSets"
    splits.mkdir(parents=True, exist_ok=True)
    (splits / "val.txt").write_text("".join(s + "\n" for s in samples))
    # This sample is for validation only; it must not silently become training data.
    print(f"Prepared {len(samples)} validation frames at {target}")


if __name__ == "__main__":
    main()
