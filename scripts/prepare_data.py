"""Download official KITTI tracking data. Default: real training sequence 0000.

HTTP Range reads avoid downloading the complete 50 GB archives for a subset.
zipfile validates CRCs during extraction; existing matching files are reused.
"""
import argparse
import io
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"


class RangeReader(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        self.session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
        response = self.session.head(url, timeout=60)
        response.raise_for_status()
        self.size = int(response.headers["Content-Length"])
        self.pos = 0
        self.start = 0
        self.buffer = b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos if whence == 1 else self.size) + offset
        if self.pos < 0:
            raise ValueError("Negative seek")
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.start <= self.pos and self.pos + n <= self.start + len(self.buffer)):
            end = min(self.size - 1, self.pos + max(n, 8 * 1024 * 1024) - 1)
            response = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=180)
            response.raise_for_status()
            if response.status_code != 206:
                raise RuntimeError("Server did not honor HTTP Range; refusing full archive transfer")
            expected = f"bytes {self.pos}-{end}/{self.size}"
            if response.headers.get("Content-Range") != expected:
                raise IOError(f"Wrong HTTP Range response: {response.headers.get('Content-Range')}, expected {expected}")
            self.start, self.buffer = self.pos, response.content
        result = self.buffer[self.pos - self.start:self.pos - self.start + n]
        if len(result) != n:
            raise IOError("Incomplete HTTP Range response")
        self.pos += n
        return result

    def close(self):
        self.session.close()
        super().close()


def extract(archive, target, predicate):
    target = target.resolve()
    members = [info for info in archive.infolist() if not info.is_dir() and predicate(info.filename)]
    for idx, info in enumerate(members, 1):
        dest = (target / info.filename).resolve()
        if not dest.is_relative_to(target):
            raise ValueError(f"Unsafe archive path: {info.filename}")
        if dest.exists() and dest.stat().st_size == info.file_size:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_suffix(dest.suffix + ".part")
        with archive.open(info) as source, temp.open("wb") as output:
            shutil.copyfileobj(source, output)
        temp.replace(dest)
        if idx % 20 == 0 or idx == len(members):
            print(f"  {idx}/{len(members)}: {info.filename}", flush=True)
    return len(members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["sample", "training", "all"], default="sample")
    parser.add_argument("--sequence", default="0000")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    target = ROOT / "data/kitti/tracking"
    downloads = ROOT / "downloads"
    downloads.mkdir(exist_ok=True)
    archives = ["data_tracking_calib.zip", "data_tracking_label_2.zip"]
    if not args.metadata_only:
        archives += ["data_tracking_image_2.zip", "data_tracking_velodyne.zip"]
    stats = {}
    for name in archives:
        print(f"Preparing {name} ({args.scope})", flush=True)
        small = name in archives[:2]
        if small or args.scope == "all":
            path = downloads / name
            subprocess.run(["curl.exe", "-fL", "--retry", "5", "--connect-timeout", "30",
                            "-C", "-", BASE + name, "-o", str(path)], check=True)
            with zipfile.ZipFile(path) as archive:
                stats[name] = extract(archive, target, lambda _: True)
        else:
            prefix = f"training/{'image_02' if 'image' in name else 'velodyne'}/"
            if args.scope == "sample":
                prefix += args.sequence + "/"
            with RangeReader(BASE + name) as reader, zipfile.ZipFile(reader) as archive:
                stats[name] = extract(archive, target, lambda name: name.startswith(prefix))
                if stats[name] == 0:
                    raise RuntimeError(f"No files found for {prefix}")
    # Seqmaps describe only complete, locally available image/point-cloud pairs.
    for split in ("training", "testing"):
        folder = target / split
        rows = []
        for seq in sorted((folder / "velodyne").glob("*")):
            lidar = {p.stem for p in seq.glob("*.bin")}
            images = {p.stem for p in (folder / "image_02" / seq.name).glob("*.png")}
            if lidar and lidar == images:
                frames = sorted(map(int, lidar))
                if frames != list(range(frames[-1] + 1)):
                    raise RuntimeError(f"Non-contiguous frames in {seq}")
                # This bundled TrackEval interprets column 4 as a frame count.
                rows.append(f"{seq.name} empty 000000 {len(frames):06d}\n")
        if rows:
            (folder / f"evaluate_tracking.seqmap.{split}").write_text("".join(rows))
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts/data-preparation.json").write_text(json.dumps(
        {"scope": args.scope, "sequence": args.sequence, "metadata_only": args.metadata_only,
         "archive_files_selected": stats}, indent=2))
    print("Data preparation complete.", flush=True)


if __name__ == "__main__":
    main()
