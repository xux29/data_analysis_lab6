# Lab06：本机配置与复现指南

更新：2026-11-09。仓库位置：`D:\data\data_analysis\data_analysis_lab6`。

本文已迁移到 `docs/guide.md`。后续项目文档统一放在 `docs/`；训练说明见 [training.md](training.md)。下文文件路径和命令均相对于仓库根目录，不是 `docs/`。

菜单 6、7 现默认处理全部本地完整的 KITTI training 序列，跳过下载中的不完整序列，并自动生成独立数据快照和评测范围；详见 [training.md](training.md)。下文的 0000 路径和分数是早期单序列基线记录；直接调用 Python 样本脚本、不加 `--all-local`，仍可运行 0000 模式。

## 1. 实验要求与文件导航

讲义 `lec-6-2025.pdf` 第 83 页将 Lab6 标为 optional：阅读两篇检测/跟踪论文和硕士论文，尝试运行两篇论文的开源代码，提交包含结果与评论的 PDF。截止日期以课程平台为准。提取论文文本不等于完成精读，本文不把阅读或未运行的实验标记为已完成。

已遍历文件清单，检查两份 README、配置、安装脚本、检测/融合/跟踪入口、CUDA 扩展与评测代码。

| 路径 | 内容 |
|---|---|
| `lec-6-2025.pdf` | 课程讲义，84 页 |
| `Joint_Multi-Object_Detection_and_Tracking_*.pdf` | JMODT 在线检测与跟踪论文 |
| `BiTrack_Bidirectional_Offline_*.pdf` | BiTrack 离线双向跟踪论文 |
| `12032943-黄珂邈-*.pdf` | 硕士论文 |
| `extracted_papers.txt` | 已有论文文本，不是实验结果 |
| `JMODT/` | [作者代码](https://github.com/Kemo-Huang/JMODT)，包含三个 CUDA 扩展 |
| `BiTrack/` | [作者代码](https://github.com/Kemo-Huang/BiTrack)，含检测、分割、融合、跟踪和 TrackEval |
| `scripts/` | 本次添加的配置、下载与验证脚本 |
| `requirements-local.txt` | 本机依赖约束，PyTorch 单独安装 |
| `data/kitti/` | 两个项目共用的数据，不提交 Git |
| `downloads/` | 标定、标签压缩包及作者权重，不提交 Git |
| `artifacts/` | 检查记录及环境快照，不提交 Git |

两个代码目录已经随本仓库提供，无需重复 clone。

## 2. 实测硬件与版本选择

| 项目 | 本机情况 |
|---|---|
| 系统 | Windows / PowerShell |
| GPU | NVIDIA GeForce RTX 5080，16303 MiB 显存 |
| 驱动 | 595.95 |
| `nvidia-smi` CUDA Version | 13.2；这是驱动支持上限，不代表已安装 Toolkit |
| D 盘可用空间 | 配置开始时约 1 TB |
| Python | 工作目录独立安装 CPython 3.11.18 |
| 虚拟环境 | 本仓库 `.venv` |
| 已安装 GPU 框架 | PyTorch 2.7.1 + cu128 / torchvision 0.22.1 |
| CUDA 编译目标 | `TORCH_CUDA_ARCH_LIST=12.0` |
| 已安装本地工具链 | CUDA 12.8.1 / MSVC 14.38 / Windows SDK 22621 |

原指南里的 RTX 3050 Laptop、4 GB 显存、已有 conda `data_analysis` 环境均不适用于本机。

[PyTorch 2.7 官方说明](https://pytorch.org/blog/pytorch-2-7/)确认 Blackwell 与 CUDA 12.8 支持。JMODT 上游测试组合是 Python 3.8 / PyTorch 1.9 / CUDA 11.1，不能直接用于 RTX 5080。使用新 PyTorch 后仍需实际编译并验证旧扩展。

## 3. 使用环境

从仓库根目录运行：

```powershell
cd D:\data\data_analysis\data_analysis_lab6
$python = '.\.venv\Scripts\python.exe'
& $python --version
& $python -m pip check
```

本机默认 PowerShell 策略会阻止 `.ps1`，建议直接调用解释器和本次提供的环境启动器，无需修改系统策略：

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts\run.py nvcc.exe --version
.\.venv\Scripts\python.exe scripts\run_bitrack_sample.py
.\.venv\Scripts\python.exe scripts\run.py python scripts\run_jmodt_sample.py
```

VS Code 请选择 `.venv\Scripts\python.exe`；仓库内 `.vscode/settings.json` 在以本仓库为工作区根目录打开时生效。

重建依赖时执行，现有环境无需重复安装：

```powershell
python -m pip install -r requirements-local.txt
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
```

`scripts/run.py` 为子进程设置 Python、CUDA、MSVC、SDK 和源码导入路径；例如 `python scripts/run.py --cwd BiTrack python setup.py build_ext --inplace`。它避免了 PowerShell 激活脚本的策略限制。

固定 NumPy 1.26.4 避免 NumPy 2 与旧代码的接口差异，固定 OR-Tools 9.10.4067。使用 NVIDIA 维护的 `numba-cuda==0.30.4` 修复旧 Numba CUDA 后端的初始化错误。BiTrack 还实际导入 `nuscenes-devkit`、`rtree`、`shapely`、`scikit-learn`、`pyquaternion`、`pycocotools`，不能只装 JMODT requirements。Open3D 是可视化附加依赖，核心环境不要求它。

## 4. 已准备的真实数据

按本次选择，先用训练数据中的真实序列 `0000`，跑通后再扩展。该序列也属于 JMODT 上游验证划分。

```text
data/kitti/
  tracking/
    training/
      image_02/0000/000000.png ... 000153.png   # 154 张
      velodyne/0000/000000.bin ... 000153.bin   # 154 帧
      calib/0000.txt ... 0020.txt
      label_02/0000.txt ... 0020.txt
      img_hw.json
      evaluate_tracking.seqmap.training
    testing/calib/                              # 仅标定
  tracking_object/
    ImageSets/val.txt
    training/{image_2,velodyne,calib,label_2}/
    training/{sample2frame,seq2sample}.txt
```

标定压缩包含 training/testing 的 50 份标定，标签压缩包含 21 个训练序列标签；这不表示下载了全部序列的图像和点云。JMODT 格式优先使用 NTFS 硬链接，不重复占用整份图像/点云空间。

数据来自 [KITTI 官方项目](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)的公开存储 `https://s3.eu-central-1.amazonaws.com/avg-kitti/`：`data_tracking_calib.zip`、`data_tracking_label_2.zip`、`data_tracking_image_2.zip`、`data_tracking_velodyne.zip`。

脚本通过 HTTP Range 选取所需序列，提取时检查 ZIP CRC，不为单序列下载完整约 50 GB 压缩包。重复执行复用大小匹配的已解压文件，中断的 `.part` 文件重新提取。

```powershell
python scripts\prepare_data.py --scope sample --sequence 0000
python scripts\prepare_jmodt_sample.py
cd BiTrack
python data_processing\save_img_shapes.py configs\voxel\local.ini training
cd ..
```

`prepare_jmodt_sample.py` 只准备 0000 的验证数据，不生成训练划分。上游 `tools/kitti_converter.py` 默认遍历完整 21 个训练序列和 29 个测试序列，还会清理已有转换目录，不适用于当前单序列数据。

以后扩展：

```powershell
# 全部训练图像与点云，分段下载
python scripts\prepare_data.py --scope training
# 训练与测试数据，下载两个完整大压缩包后解压
python scripts\prepare_data.py --scope all
```

seqmap 只包含本地同时有完整图像和点云的序列。仓库内 TrackEval 将第四列解释为帧数，0000 应为 `000154`。单序列数字不能与论文完整数据划分的数字直接比较。TrackEval 的 KITTI 入口评估投影后的 **2D 跟踪框**，不能把其输出写成 3D HOTA。

## 5. 已下载的作者权重

| 模型 | 使用路径 | 大小 |
|---|---|---|
| VoxelRCNN | `BiTrack/detection/voxel_rcnn/voxel_rcnn.pth` | 30,455,937 字节 |
| SpatialEmbedding | `BiTrack/segmentation/spatial_embeddings/spatial_embeddings.pth` | 9,178,719 字节 |
| PointTrack | `BiTrack/segmentation/point_track/point_track.pth` | 5,730,801 字节 |
| JMODT | `JMODT/checkpoints/jmodt.pth` | 约 67.2 MB，精确大小见本机检查记录 |

来源是上游 README 中的 [BiTrack 作者目录](https://drive.google.com/drive/folders/1OBJPBAAJPf3pEXHRlNywmAERPnHXt7tt)和 [JMODT 完整模型](https://drive.google.com/file/d/1HtQnGiMuhku1rs0hCn95F0UQ40wzmmE0/view)。JMODT 已有训练好的模型，评测前不必重新训练。

权重已存在、可以反序列化、完成模型推理是不同验证阶段，最终以实际检查记录为准。

## 6. 编译与运行

本地工具位于仓库上一级 `.tools`。PyTorch 的 CUDA 运行库与编译 `.cu` 所需的 `nvcc` 是不同依赖。`scripts/setup_cuda.py` 从 [NVIDIA 官方 CUDA 12.8.1 分发目录](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json)准备本地编译工具；完整包检查 SHA256，按需提取的头文件检查 ZIP CRC。

本机 BiTrack 配置为 `configs/voxel/local.ini`：根目录 `../data/kitti/tracking`，检测 batch size 为 1，其余保留上游配置。`tau=8`、`t_hit=6`、`t_miss=28`，以配置文件为准。

需要编译的扩展：

- JMODT：`iou3d_cuda`、`pointnet2_cuda`、`roipool3d_cuda`。
- BiTrack 检测：`iou3d_nms_cuda`、`pointnet2_stack_cuda`，VoxelRCNN 另需支持本机 GPU 的 `spconv`。
- BiTrack 的 NCD/CD 匹配本身不使用 CUDA IoU；本次把对应导入移入 IoU 函数，允许独立验证默认跟踪路径，没有添加近似检测算子。

工具链就绪后，在各子目录执行：

```powershell
cd BiTrack
python setup.py build_ext --inplace
cd ..\JMODT
python setup.py build_ext --inplace
cd ..
```

BiTrack 完整执行顺序如下，前提是依赖与算子已验证：

```powershell
cd BiTrack
python data_processing\save_img_shapes.py configs\voxel\local.ini training
python kitti_3d_detection.py configs\voxel\local.ini training --inference
python kitti_2d_mots.py configs\voxel\local.ini training
python data_processing\crop_points.py configs\voxel\local.ini training
python kitti_2d_3d_det_fusion.py configs\voxel\local.ini training
python kitti_3d_tracking.py configs\voxel\local.ini forward training
python kitti_3d_tracking.py configs\voxel\local.ini backward training --backward
python kitti_trajectory_refinement.py configs\voxel\local.ini final training forward backward
python TrackEval\scripts\run_kitti.py --TIME_PROGRESS False --PRINT_CONFIG False --GT_FOLDER ../data/kitti/tracking/training --TRACKERS_FOLDER output/kitti/training --CLASSES_TO_EVAL car --TRACKERS_TO_EVAL final --SPLIT_TO_EVAL training
cd ..
```

已把 BiTrack 3D 检测入口的固定 21 序列循环改为扫描本地可用序列，并对跟踪和融合的帧文件按编号排序。完整流程已有 `scripts/run_bitrack_sample.py` 封装；若检测与分割均已完成，可加 `--reuse-inference` 复用这两步的真实输出。跟踪需要检测文件与融合产生的 `good_dets_3d.pkl`，不能直接使用官方 2D 参考检测替代。

JMODT 验证入口为 `tools/eval.py --data_root ../data/kitti --ckpt checkpoints/jmodt.pth`，默认遍历完整 `VALID_SEQ_ID`。本次提供 `scripts/run_jmodt_sample.py` 将本次进程的验证序列限定为 0000，保持上游配置文件不变；当前 `val.txt` 含 154 帧。使用上述环境启动器运行。没有使用 GT 标签冒充检测输入。

## 7. 实际进度与报告

环境、GPU、数据和扩展的检查结果保存在 `artifacts/environment-check.json`；已安装包的完整版本快照在 `artifacts/requirements-installed.txt`。本次六项检查全部通过：CUDA 运算、BiTrack NCD/匈牙利匹配、BiTrack 两个扩展、JMODT 三个扩展、TrackEval、spconv 稀疏卷积。两个项目的 CUDA IoU 均执行了相同框 IoU=1 的检查。154 张图像通过解码检查，154 帧点云通过维度及有限数值检查；`pip check` 通过。

### 真实序列 0000 的本机结果

两个模型都已完成真实 154 帧推理和跟踪，没有用 GT 冒充检测。下表统一使用仓库内 TrackEval / Car / 2D KITTI 跟踪协议；仅验证可运行性，不代表完整论文复现或公平的整体算法排名。

| 方法 | HOTA | MOTA | IDF1 | IDSW |
|---|---:|---:|---:|---:|
| BiTrack（VoxelRCNN + SpatialEmbedding，正反向融合与精修） | 75.539 | 66.977 | 85.598 | 2 |
| JMODT（作者完整权重，MIP 关联） | 73.501 | 67.442 | 81.136 | 1 |

结果文件：

- `BiTrack/output/kitti/training/final/car_summary.txt`
- `BiTrack/output/kitti/training/final/data/0000.txt`
- `JMODT/output/trackeval/sample0000/car_summary.txt`
- `JMODT/output/sample0000/val/0000.txt`
- `artifacts/bitrack-*.log`、`artifacts/jmodt-sample.log`、`artifacts/jmodt-tracking.log`、`artifacts/jmodt-trackeval.log`

JMODT 自带的旧评测脚本另外输出 MOTA=0.679070，与上述现代 TrackEval 协议的 MOTA=67.442 不同，报告中应注明协议，不能混用。本次还修复了 `JMODT/tools/eval.py` 中 MIP 分支的 `score_thresh` 和 `match_thresh` 未初始化错误；初值与 Tracker 的默认值相同，均为 0。

复用已生成的 JMODT 检测结果，只运行跟踪与评测：

```powershell
.\.venv\Scripts\python.exe scripts\run.py python scripts\run_jmodt_sample.py --reuse-detections
```

当前状态：Python、GPU 框架、编译工具、五个 CUDA 扩展、作者权重、真实序列下载、两份代码的单序列运行与评测均已完成。尚未下载完整图像/点云数据集，也未重新训练、完成论文精读或生成课程 PDF 报告。

报告建议包括方法关系、硬件与依赖、数据子集与划分、运行命令、真实结果与可视化、失败原因与个人评论。原指南中的“提取文本即完成精读”、固定完成天数、所有 PDF 都加密等未经验证的说法已移除。
