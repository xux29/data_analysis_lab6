"""Small CUDA training-loop checks, not JMODT model training or accuracy tests."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from run import ROOT, environment


def main():
    sys.path.insert(0, str(ROOT / "JMODT"))
    from jmodt.utils.train_utils import Trainer
    artifacts = (ROOT / "artifacts").resolve()
    assert artifacts.is_relative_to(ROOT.resolve())
    artifacts.mkdir(exist_ok=True)
    # Exercise the actual shared trainer with and without validation on a tiny model.
    with tempfile.TemporaryDirectory(dir=artifacts, prefix="training-check-") as temporary:
        for validation in (False, True):
            torch.manual_seed(17)
            model = torch.nn.Linear(2, 1).cuda()
            before = model.weight.detach().clone()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1)
            folder = Path(temporary) / str(validation)
            folder.mkdir()

            def loss_fn(network, batch):
                loss = (network(batch) - 1).square().mean()
                return loss, {}, {}

            trainer = Trainer(model, list(model.parameters()), loss_fn, optimizer, str(folder),
                              scheduler, loss_fn, None)
            # GradScaler may skip its initial step while calibrating FP16 scale.
            batches = [torch.ones((2, 2), device="cuda") for _ in range(4)]
            trainer.train(0, 0, 1, batches, batches if validation else None)
            assert not torch.equal(before, model.weight)
            state = torch.load(folder / "checkpoint_epoch_1.pth", weights_only=True)
            assert state["epoch"] == 1 and state["optimizer_state"]
            assert (folder / "best_model.pth").exists() == validation
    env = environment()
    env["LAB_NO_PAUSE"] = "1"
    # Missing full training data is expected in the current sample-only workspace.
    command = ["cmd.exe", "/d", "/c", str(ROOT / "scripts/windows/03_train_jmodt_finetune.bat"), "--check"]
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(result.stdout)
    if not (ROOT / "data/kitti_train/tracking_object/ImageSets/train.txt").exists():
        assert result.returncode == 2 and "Missing training split" in result.stdout
    else:
        assert result.returncode == 0
    print("PASS: CUDA training loop with/without validation; checkpoint saving; BAT preflight and exit code.")


if __name__ == "__main__":
    main()
