"""Verify multi-sequence selection and conversion without downloading data or running models."""
import tempfile
from pathlib import Path

import local_eval_data as local
from run import ROOT


def main():
    artifacts = (ROOT / "artifacts").resolve()
    assert artifacts.is_relative_to(ROOT.resolve())
    artifacts.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=artifacts, prefix="local-eval-check-") as name:
        sandbox = Path(name)
        local.ROOT = sandbox
        evaluator = sandbox / "JMODT/jmodt/tracking/kitti_evaluate.py"
        evaluator.parent.mkdir(parents=True)
        evaluator.write_text("seqmap = {'0000': '2', '0001': '3', '0002': '2'}\n")
        raw = sandbox / "data/kitti/tracking/training"
        for seq, count in (("0000", 2), ("0001", 3), ("0002", 1)):
            for category, suffix in (("image_02", ".png"), ("velodyne", ".bin")):
                folder = raw / category / seq
                folder.mkdir(parents=True)
                for frame in range(count):
                    (folder / f"{frame:06d}{suffix}").write_bytes(b"fixture")
            for category in ("calib", "label_02"):
                folder = raw / category
                folder.mkdir(exist_ok=True)
                text = "calibration" if category == "calib" else "".join(
                    f"{i} 5 Car 0 0 0 0 0 10 10 1 1 1 0 0 10 0\n" for i in range(count))
                (folder / f"{seq}.txt").write_text(text)
        selected = local.discover_local_sequences()
        assert selected == {"0000": 2, "0001": 3}
        root, tag = local.prepare_local_eval(selected, convert=True)
        assert tag.startswith("local_")
        converted = root / "tracking_object"
        assert (converted / "ImageSets/val.txt").read_text().split() == [f"{i:06d}" for i in range(5)]
        mapping = (converted / "training/sample2frame.txt").read_text().splitlines()
        assert mapping[2] == "000002 0001 000000"
        a = (converted / "training/label_2/000000.txt").read_text().split()[-1]
        b = (converted / "training/label_2/000002.txt").read_text().split()[-1]
        assert a != b, "Identical raw IDs from different sequences must remain distinct"
        assert not (root / "tracking/training/image_02/0002").exists()
        assert len((root / "tracking/training/evaluate_tracking.seqmap.training").read_text().splitlines()) == 2
        again, same_tag = local.prepare_local_eval(selected, convert=True)
        assert again == root and same_tag == tag
    print("PASS: complete/incomplete selection, two-sequence conversion, unique IDs, seqmap, repeat preparation.")


if __name__ == "__main__":
    main()
