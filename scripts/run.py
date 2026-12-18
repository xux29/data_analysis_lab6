"""Run a command with this workspace's Python/CUDA/MSVC environment.

Example: .venv\Scripts\python.exe scripts/run.py --cwd BiTrack python setup.py build_ext --inplace
"""
import argparse
import os
import subprocess
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def environment():
    env = os.environ.copy()
    tools = ROOT.parent / ".tools"
    paths = [str(ROOT / ".venv/Scripts"), str(tools / "mingit/cmd")]
    env.update(PYTHONUTF8="1", VIRTUAL_ENV=str(ROOT / ".venv"),
               PYTHONPATH=os.pathsep.join([str(ROOT / "JMODT"), str(ROOT / "BiTrack")]),
               TORCH_CUDA_ARCH_LIST="12.0", MAX_JOBS="2")
    cuda = tools / "cuda"
    if (cuda / "bin/nvcc.exe").exists():
        paths.append(str(cuda / "bin"))
        env.update(CUDA_HOME=str(cuda), CUDA_PATH=str(cuda))
    compiler = sorted((tools / "msvc/VC/Tools/MSVC").glob("*"))
    sdk = tools / "msvc/Windows Kits/10"
    versions = sorted((sdk / "Include").glob("*"))
    if compiler and versions:
        vc, version = compiler[-1], versions[-1].name
        paths += [str(vc / "bin/Hostx64/x64"), str(sdk / f"bin/{version}/x64")]
        env["INCLUDE"] = os.pathsep.join(map(str, [vc / "include", *[sdk / f"Include/{version}/{p}" for p in ("ucrt", "shared", "um", "winrt")]]))
        env["LIB"] = os.pathsep.join(map(str, [vc / "lib/x64", sdk / f"Lib/{version}/ucrt/x64", sdk / f"Lib/{version}/um/x64"]))
        env.update(DISTUTILS_USE_SDK="1", MSSdk="1", VSCMD_ARG_TGT_ARCH="x64")
    env["PATH"] = os.pathsep.join(paths + [env.get("PATH", "")])
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cwd", default=".")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error("Provide a command")
    if args.command[0] == "python":
        args.command[0] = sys.executable
    env = environment()
    args.command[0] = shutil.which(args.command[0], path=env["PATH"]) or args.command[0]
    return subprocess.call(args.command, cwd=ROOT / args.cwd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
