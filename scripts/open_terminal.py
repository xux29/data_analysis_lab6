"""Open an interactive CMD using the project's existing environment."""
import subprocess
from run import ROOT, environment


if __name__ == "__main__":
    print("Project:", ROOT, flush=True)
    print("Python:", ROOT / ".venv/Scripts/python.exe", flush=True)
    raise SystemExit(subprocess.call(["cmd.exe", "/K"], cwd=ROOT, env=environment()))
