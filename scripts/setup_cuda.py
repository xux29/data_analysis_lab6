"""Assemble a workspace-local CUDA 12.8 compiler from official NVIDIA archives."""
import hashlib
import shutil
import zipfile
from pathlib import Path

import requests

from prepare_data import RangeReader

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT.parent / ".tools"
DEST = TOOLS / "cuda"
BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"


def main():
    response = requests.get(BASE + "redistrib_12.8.1.json", timeout=60)
    response.raise_for_status()
    manifest = response.json()
    packages = ["cuda_nvcc", "cuda_cudart", "cuda_cccl", "cuda_nvtx",
                "libcublas", "libcusparse", "libcurand", "libcusolver"]
    for package in packages:
        info = manifest[package]["windows-x86_64"]
        url = BASE + info["relative_path"]
        headers_only = package.startswith("lib")
        print(f"Preparing {package} (headers only: {headers_only})", flush=True)
        if headers_only and package != "libcurand":
            source = RangeReader(url)
        else:
            local = TOOLS / Path(info["relative_path"]).name
            if not local.exists() or hashlib.sha256(local.read_bytes()).hexdigest() != info["sha256"]:
                with requests.get(url, stream=True, timeout=180) as download:
                    download.raise_for_status()
                    with local.open("wb") as output:
                        for block in download.iter_content(1024 * 1024):
                            output.write(block)
            if hashlib.sha256(local.read_bytes()).hexdigest() != info["sha256"]:
                raise RuntimeError(f"SHA256 mismatch: {local}")
            source = local.open("rb")
        with source, zipfile.ZipFile(source) as archive:
            for item in archive.infolist():
                relative = Path(*Path(item.filename).parts[1:])
                if item.is_dir() or (headers_only and "include" not in relative.parts):
                    continue
                dest = (DEST / relative).resolve()
                if not dest.is_relative_to(DEST.resolve()):
                    raise ValueError(f"Unsafe path: {item.filename}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as src, dest.open("wb") as output:
                    shutil.copyfileobj(src, output)
    print(f"CUDA compiler ready at {DEST}", flush=True)


if __name__ == "__main__":
    main()
