"""Evaluate local SafeAuto-BDDX clips against their archived annotations."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import time

ROOT = Path(__file__).resolve().parent
PROMPT = (
    "Watch this driving clip. Describe the main visible action of the ego vehicle "
    "and its reason if visually supported. Use two short English lines, beginning "
    "with Action: and Reason:. If the reason is unclear, say unclear."
)
FIELDS = (
    "clip", "reference_action", "reference_reason", "prediction_action",
    "prediction_reason", "action_token_f1", "reason_token_f1", "raw_prediction",
    "error", "seconds",
)


def token_f1(prediction, reference):
    if not reference.strip():
        return ""
    predicted = Counter(re.findall(r"[a-z0-9]+", prediction.lower()))
    expected = Counter(re.findall(r"[a-z0-9]+", reference.lower()))
    return round(2 * sum((predicted & expected).values()) /
                 max(1, sum(predicted.values()) + sum(expected.values())), 4)


def wait_for_gpu():
    while True:
        free = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"], text=True,
        )
        if int(free.strip()) >= 9000:
            return
        print(f"Waiting for GPU 0: {free.strip()} MiB free", flush=True)
        time.sleep(30)


def write_summary(path, rows, total):
    success = [row for row in rows.values() if not row["error"]]
    summary = {"archive_clips": total, "successful": len(success),
               "errors": len(rows) - len(success), "pending": total - len(rows)}
    for field in ("action_token_f1", "reason_token_f1"):
        values = [float(row[field]) for row in success if row[field] != ""]
        summary[field] = {"count": len(values),
                          "mean": round(sum(values) / len(values), 4) if values else None}
    summary["mean_seconds_per_clip"] = (
        round(sum(float(row["seconds"]) for row in success) / len(success), 2)
        if success else None
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("Test", "Processed"), default="Test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--wait-for-gpu", action="store_true")
    args = parser.parse_args()
    split = f"BDDX_{args.split}"
    out = ROOT / "bddx_results" / split
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "comparison.csv"
    rows = {}
    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = {row["clip"]: row for row in csv.DictReader(stream)}

    with tarfile.open(ROOT / "bddx" / "SafeAuto-BDDX" / f"{split}.tar") as archive:
        members = [m for m in archive if m.isfile()]
        videos = {PurePosixPath(m.name).stem: m for m in members if m.name.endswith(".mp4")}
        annotations = {PurePosixPath(m.name).stem: m for m in members
                       if PurePosixPath(m.name).parent.name == "info" and m.name.endswith(".json")}
        pending = [clip for clip in sorted(videos) if clip not in rows]
        write_summary(out / "summary.json", rows, len(videos))
        print(f"{split}: {len(videos)} videos, {len(videos.keys() & annotations.keys())} paired")
        if not pending:
            return
        if args.wait_for_gpu:
            wait_for_gpu()
        from qwen_video import load_model, predict
        processor, model = load_model(str(ROOT / "models" / "Qwen3-VL-8B-Instruct"))
        clip_path = out / "current.mp4"
        with csv_path.open("a", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            if stream.tell() == 0:
                writer.writeheader()
            for clip in pending[:args.limit]:
                row = dict.fromkeys(FIELDS, "")
                row["clip"] = clip
                start = time.monotonic()
                try:
                    reference = json.load(archive.extractfile(annotations[clip]))
                    labels = {k: v for part in reference["comment"] for k, v in part.items()}
                    row["reference_action"] = labels.get("action", "")
                    row["reference_reason"] = labels.get("justification", "")
                    clip_path.write_bytes(archive.extractfile(videos[clip]).read())
                    raw = predict(processor, model, clip_path, PROMPT, 64)
                    row["raw_prediction"] = raw
                    action = re.search(r"^\s*Action:\s*([^\r\n]+)", raw, re.I | re.M)
                    reason = re.search(r"^\s*Reason:\s*([^\r\n]+)", raw, re.I | re.M)
                    if not action or not reason:
                        raise ValueError("Prediction lacks Action or Reason")
                    for field, match in (("action", action), ("reason", reason)):
                        row[f"prediction_{field}"] = match[1].strip()
                        row[f"{field}_token_f1"] = token_f1(match[1], row[f"reference_{field}"])
                except RuntimeError:
                    raise
                except (ValueError, KeyError, OSError) as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    clip_path.unlink(missing_ok=True)
                row["seconds"] = round(time.monotonic() - start, 3)
                writer.writerow(row)
                stream.flush()
                rows[clip] = row
                if len(rows) <= 5 or len(rows) % 25 == 0:
                    write_summary(out / "summary.json", rows, len(videos))
                    print(f"{split}: {len(rows)}/{len(videos)}", flush=True)
        write_summary(out / "summary.json", rows, len(videos))


if __name__ == "__main__":
    main()
