"""Select complete local KITTI sequences and create a shared evaluation snapshot."""
import ast
import hashlib
import json

from prepare_jmodt_sample import link
from run import ROOT


def discover_local_sequences():
    tree = ast.parse((ROOT / "JMODT/jmodt/tracking/kitti_evaluate.py").read_text(encoding="utf-8"))
    counts = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "seqmap" for t in node.targets))
    source = ROOT / "data/kitti/tracking/training"
    candidates = sorted({p.name for category in ("image_02", "velodyne")
                         for p in (source / category).glob("*") if p.is_dir()})
    selected, skipped = {}, []
    for seq in candidates:
        expected = {f"{i:06d}" for i in range(int(counts.get(seq, 0)))}
        images = {p.stem for p in (source / "image_02" / seq).glob("*.png")}
        lidar = {p.stem for p in (source / "velodyne" / seq).glob("*.bin")}
        partial = any((source / "image_02" / seq).glob("*.part")) or any((source / "velodyne" / seq).glob("*.part"))
        metadata = all((source / category / f"{seq}.txt").is_file() for category in ("calib", "label_02"))
        if expected and images == lidar == expected and not partial and metadata:
            selected[seq] = len(expected)
        else:
            skipped.append(f"{seq}: images={len(images)}, LiDAR={len(lidar)}, expected={len(expected)} (incomplete)")
    for item in skipped:
        print("Skipping " + item, flush=True)
    if not selected:
        raise SystemExit("No complete local KITTI training sequences found.")
    print("Selected complete local sequences: " + ", ".join(f"{s} ({n} frames)" for s, n in selected.items()), flush=True)
    return selected


def prepare_local_eval(selected, convert=False):
    key = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()[:10]
    root = ROOT / "data/local_eval" / key
    source = ROOT / "data/kitti/tracking/training"
    target = root / "tracking/training"
    for seq, count in selected.items():
        for category, suffix in (("image_02", ".png"), ("velodyne", ".bin")):
            for i in range(count):
                name = f"{i:06d}{suffix}"
                link(source / category / seq / name, target / category / seq / name)
        for category in ("calib", "label_02"):
            link(source / category / f"{seq}.txt", target / category / f"{seq}.txt")
    (target / "evaluate_tracking.seqmap.training").write_text("".join(
        f"{seq} empty 000000 {count:06d}\n" for seq, count in selected.items()))
    (root / "selection.json").write_text(json.dumps(selected, indent=2))
    if convert:
        converted = root / "tracking_object/training"
        sample_id, identities, mappings, seq_rows, samples = 0, {}, [], [], []
        for seq, count in selected.items():
            labels, seq_samples = {}, []
            for line in (source / "label_02" / f"{seq}.txt").read_text().splitlines():
                parts = line.split()
                tid = int(parts[1])
                if tid != -1:
                    tid = identities.setdefault((seq, tid), len(identities) + 1)
                labels.setdefault(int(parts[0]), []).append(" ".join(parts[2:] + [str(tid)]) + "\n")
            for frame in range(count):
                sample = f"{sample_id:06d}"
                for category, dest, suffix in (("image_02", "image_2", ".png"), ("velodyne", "velodyne", ".bin")):
                    link(source / category / seq / f"{frame:06d}{suffix}", converted / dest / (sample + suffix))
                link(source / "calib" / f"{seq}.txt", converted / "calib" / (sample + ".txt"))
                label = converted / "label_2" / (sample + ".txt")
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("".join(labels.get(frame, [])))
                mappings.append(f"{sample} {seq} {frame:06d}\n")
                samples.append(sample + "\n")
                seq_samples.append(sample)
                sample_id += 1
            seq_rows.append(f"{seq} {' '.join(seq_samples)}\n")
        (converted / "sample2frame.txt").write_text("".join(mappings))
        (converted / "seq2sample.txt").write_text("".join(seq_rows))
        splits = root / "tracking_object/ImageSets"
        splits.mkdir(exist_ok=True)
        (splits / "val.txt").write_text("".join(samples))
    return root, "local_" + key
