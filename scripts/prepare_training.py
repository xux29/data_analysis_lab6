"""One-click full tracking-training data download and isolated JMODT conversion."""
import subprocess
import sys
from run import ROOT, environment


if __name__ == "__main__":
    for command in (["scripts/prepare_data.py", "--scope", "training"],
                    ["scripts/prepare_jmodt_training.py"]):
        result = subprocess.call([sys.executable, *command], cwd=ROOT, env=environment())
        if result:
            raise SystemExit(result)
