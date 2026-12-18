"""Record actual GPU, dependencies, data and extension status in artifacts/."""
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def probe(code, cwd):
    env = dict(os.environ, PYTHONUTF8="1")
    env["PYTHONPATH"] = str(ROOT / "JMODT") + os.pathsep + str(ROOT / "BiTrack")
    proc = subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    return {"ok": proc.returncode == 0, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}


def main():
    report = {"python": sys.version, "executable": sys.executable, "probes": {}}
    probes = {
        "gpu": (ROOT, "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0)); x=torch.arange(1024,device='cuda',dtype=torch.float32); assert x.sum().item()==523776; print('CUDA tensor calculation passed')"),
        "bitrack_ncd": (ROOT / "BiTrack", "import numpy as np; from tracking.tracker import compute_ncd_matrix; from tracking.association import Matcher; a=np.array([[0.,0.,0.,4.,2.,1.5,0.]]); m=compute_ncd_matrix(a,a); assert np.allclose(m,1); result=Matcher('HA').match(m,aff_thresh=.5); assert result[0][0,0]; print('NCD and Hungarian match passed')"),
        "bitrack_extensions": (ROOT / "BiTrack", "import torch; from detection.voxel_rcnn.iou3d_nms import iou3d_nms_cuda; from detection.voxel_rcnn.pointnet2_stack import pointnet2_stack_cuda; from detection.voxel_rcnn.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu; a=torch.tensor([[0.,0.,0.,4.,2.,1.5,0.]],device='cuda'); assert torch.allclose(boxes_iou3d_gpu(a,a),torch.ones((1,1),device='cuda')); print('BiTrack extensions imported; CUDA IoU identity passed')"),
        "jmodt_extensions": (ROOT / "JMODT", "import torch; from jmodt.ops.iou3d import iou3d_cuda; from jmodt.ops.pointnet2 import pointnet2_cuda; from jmodt.ops.roipool3d import roipool3d_cuda; from jmodt.ops.iou3d.iou3d_utils import boxes_iou3d_gpu; a=torch.tensor([[0.,0.,0.,1.5,2.,4.,0.]],device='cuda'); assert torch.allclose(boxes_iou3d_gpu(a,a),torch.ones((1,1),device='cuda')); print('JMODT extensions imported; CUDA IoU identity passed')"),
        "trackeval": (ROOT / "BiTrack", "import sys; sys.path.insert(0,'TrackEval'); import trackeval; print('TrackEval imported')"),
        "spconv": (ROOT / "BiTrack", "import torch; import spconv.pytorch as spconv; f=torch.ones((2,4),device='cuda'); i=torch.tensor([[0,0,0,0],[0,1,1,1]],device='cuda',dtype=torch.int32); x=spconv.SparseConvTensor(f,i,[3,3,3],1); conv=spconv.SubMConv3d(4,4,3,padding=1).cuda(); y=conv(x); torch.cuda.synchronize(); print('Sparse convolution passed', y.features.shape)"),
    }
    for name, (cwd, code) in probes.items():
        try:
            result = probe(code, cwd)
        except subprocess.TimeoutExpired:
            result = {"ok": False, "stderr": "Timed out after 180 seconds"}
        report["probes"][name] = result
        print(f"{name}: {'PASS' if result['ok'] else 'FAIL'}", flush=True)
    training = ROOT / "data/kitti/tracking/training"
    images = {p.stem for p in (training / "image_02/0000").glob("*.png")}
    lidar = {p.stem for p in (training / "velodyne/0000").glob("*.bin")}
    assert images == lidar == {f"{i:06d}" for i in range(154)}
    import numpy as np
    from PIL import Image
    for frame in sorted(images):
        with Image.open(training / "image_02/0000" / f"{frame}.png") as img:
            img.verify()
        points = np.fromfile(training / "velodyne/0000" / f"{frame}.bin", dtype=np.float32)
        assert len(points) > 0 and len(points) % 4 == 0 and np.isfinite(points).all()
    report["data"] = {"sequence": "0000", "images_verified": len(images), "lidar_frames_verified": len(lidar)}
    report["weights"] = {}
    for path in [ROOT / "JMODT/checkpoints/jmodt.pth", *sorted((ROOT / "downloads/bitrack_weights").glob("*.pth"))]:
        report["weights"][str(path.relative_to(ROOT))] = {
            "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    (output / "environment-check.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    packages = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())
    (output / "requirements-installed.txt").write_text("\n".join(packages) + "\n", encoding="utf-8")
    print("Verified 154 real images and LiDAR frames. Details: artifacts/environment-check.json")


if __name__ == "__main__":
    main()
