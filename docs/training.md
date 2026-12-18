# 两套方法的训练、环境与一键操作指南

适用机器：Windows、RTX 5080 16 GB。更新日期：2026-11-09。

不熟悉检测、跟踪、HOTA、MOTA 等术语时，可先阅读 [通俗背景知识](tracking_background.md)。

所有命令都在 `D:\data\data_analysis\data_analysis_lab6` 执行，**不要先进入 docs 再执行**。现有环境及已跑出的单序列结果见 [guide.md](guide.md)。以后新增项目文档统一放在 `docs/`；上游项目原有 README 保留原位。

## 1. 先区分训练和使用已训练模型

| 方法/组件 | 当前仓库是否提供训练入口 | 本文提供的操作 |
|---|---|---|
| JMODT | 有，`JMODT/tools/train.py` | 完整训练数据准备、关联分支微调、联合训练、续训与评测 |
| BiTrack 跟踪、双向融合、轨迹精修 | 不需要梯度训练 | 使用检测和分割输出执行跟踪与评测 |
| BiTrack 的 VoxelRCNN、SpatialEmbedding、可选 PointTrack | 当前仓库未提供对应训练器、损失函数和训练配置 | 使用作者权重；若自行训练，需引入对应上游训练工程并转换权重，详见第 8 节 |

因此，当前仓库无法提供一个真实有效的“BiTrack 全模型从零训练”命令。`kitti_3d_detection.py` 和 `kitti_2d_mots.py` 是推理入口，不是训练入口。下面的 BAT 菜单将训练与预训练模型推理分开，避免把跑通推理说成完成训练。

当前只有序列 0000 的原始图像和点云，它属于验证集，**不拿它生成训练集**。尚未下载完整训练数据，也未实际启动 50 epoch 的 JMODT 训练。本次提供的是可执行入口、数据转换器和详细操作步骤；完整网络训练效果、显存峰值需要开始训练后测量。

## 2. 最简单的操作：双击 BAT

在资源管理器中打开仓库，双击根目录 `launch.bat`：

| 菜单 | 操作 | 对应 BAT |
|---|---|---|
| 1 | 打开配置好 Python/CUDA/MSVC 的 CMD | `scripts/windows/00_open_environment.bat` |
| 2 | 检查 GPU、扩展、spconv、TrackEval 和真实样本 | `scripts/windows/01_check_environment.bat` |
| 3 | 下载全部 KITTI 训练图像/点云并转换为 JMODT 训练格式 | `scripts/windows/02_prepare_full_training.bat` |
| 4 | JMODT 关联分支微调，默认 50 epoch | `scripts/windows/03_train_jmodt_finetune.bat` |
| 5 | JMODT 联合训练，默认 50 epoch | `scripts/windows/04_train_jmodt_joint.bat` |
| 6 | BiTrack 全部本地完整序列：推理、跟踪与评测 | `scripts/windows/05_run_bitrack_sample.bat` |
| 7 | JMODT 全部本地完整序列：推理、跟踪与评测 | `scripts/windows/06_run_jmodt_sample.bat` |
| 8 | 在完整验证划分上评估微调 checkpoint | `scripts/eval_jmodt_trained.py --mode finetune` |
| 9 | 在完整验证划分上评估联合训练 checkpoint | `scripts/eval_jmodt_trained.py --mode joint` |

可直接双击上表中的单个 BAT。脚本会自动切换到仓库根目录，使用仓库 `.venv`，结束后停留在窗口显示结果；失败时显示非零退出码。选项 3 会下载大量数据，应在需要完整训练集时运行。选项 4/5 不会自动下载数据，缺数据会明确退出，不会回退到验证集训练。

菜单 6 和 7 现在都自动处理 `data/kitti/tracking/training/` 下**全部完整的本地序列**，使用作者权重。完整条件包括：图像和点云帧号都与官方序列帧数一致、标定和标签齐全、无 `.part` 文件。不完整序列会显示原因并跳过；没有完整序列时退出。每次启动扫描一次，因此刚下载好的新序列需要下次启动才纳入。

两个入口共用 `scripts/local_eval_data.py` 的选择规则。选中的数据通过硬链接（失败时复制）形成独立快照 `data/local_eval/<范围标识>/`，生成该范围的 seqmap；JMODT 自动生成该范围的转换格式与单帧评测列表。原始数据、0000 基线与训练转换目录不覆盖。不同序列范围使用不同标识，结果位于：

- BiTrack：`BiTrack/output/kitti/training/local_<范围标识>_final/`
- JMODT：`JMODT/output/trackeval/local_<范围标识>/`
- 序列清单：`data/local_eval/<范围标识>/selection.json`

两次运行期间下载可能继续完成，菜单 6 和 7 的启动日志可能选中不同范围；对比成绩前，必须确认序列清单完全一致。它们会纳入本地完整的训练部分序列，包括论文的训练划分和验证划分，所以整体数字只能标为“本地数据评测”，不能宣称为论文独立验证集成绩。仍只处理带 GT 的 training 部分，不处理缺少公开 GT 的 testing 部分。

查看本次会选择哪些数据而不启动推理：

```powershell
.\scripts\windows\05_run_bitrack_sample.bat --check
.\scripts\windows\06_run_jmodt_sample.bat --check
```

BAT 的历史文件名保留兼容，但内部已带 `--all-local`。直接调用 Python 脚本且不加该参数，仍可保留单序列 0000 验证方式。菜单 7 不会自动使用新训练权重，评测新权重使用第 7 节命令。

## 3. 确认使用哪个 Python、怎样进入环境

唯一指定的项目解释器是：

```text
D:\data\data_analysis\data_analysis_lab6\.venv\Scripts\python.exe
```

基础 Python 位于上一级 `.tools/managed-python/`，由虚拟环境引用；不要移动或删除 `.tools`。无需安装 conda，也不要使用 WindowsApps 中的 `python.exe` 占位程序。

### 方法 A：使用菜单 1 打开的 CMD

这个终端已经设置 Python、CUDA、MSVC、SDK 和 PYTHONPATH，可以直接运行：

```bat
where python
python -c "import sys; print(sys.executable)"
python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))"
python -m pip check
nvcc --version
```

`where python` 的第一项和 `sys.executable` 应指向仓库 `.venv\Scripts\python.exe`。已安装版本为 Python 3.11.18、PyTorch 2.7.1+cu128、torchvision 0.22.1+cu128；GPU 应为 RTX 5080。

### 方法 B：VS Code 的 PowerShell

```powershell
cd D:\data\data_analysis\data_analysis_lab6
$py = '.\.venv\Scripts\python.exe'
& $py -c "import sys; print(sys.executable)"
& $py -m pip check
& $py scripts\run.py nvcc.exe --version
& $py scripts\run.py python scripts\verify_environment.py
```

这里 `& $py` 明确选定解释器；`scripts/run.py` 为子进程补齐 CUDA、MSVC、SDK 和源码导入路径。该方式不需要执行 Activate.ps1，不受本机默认 PowerShell 脚本策略影响。直接激活 `.venv` 只解决 Python 路径，不能代替编译工具环境设置。

VS Code 中运行“Python: Select Interpreter”，选择上述绝对路径。若以本仓库为工作区根目录打开，`.vscode/settings.json` 已指定这个环境。

## 4. 下载训练数据并转换

先做环境检查，再运行菜单 3。也可在配置好的 CMD 中执行：

```bat
python scripts\prepare_training.py
```

PowerShell 对应：

```powershell
& $py scripts\prepare_training.py
```

这个入口顺序执行以下两步，任一步失败就退出：

```bat
python scripts\prepare_data.py --scope training
python scripts\prepare_jmodt_training.py
```

下载器从 KITTI 官方公开压缩包中提取训练部分，不下载测试图像/点云；完整图像和点云压缩包合计约 50 GB，训练部分仍是数十 GB 级的数据。保留充足磁盘空间，下载时间取决于网络。已解压且大小匹配的文件会复用；中断后重新运行相同命令。

转换器先检查 21 个训练原始序列的图像、点云和标定/标签，再写入独立目录：

```text
data/
  kitti/
    tracking/training/           # 原始 tracking 数据，两个项目共用
    tracking_object/             # 已有 0000 验证格式，保留不覆盖
  kitti_train/
    tracking/training/label_02/  # 原始 GT 的硬链接，用于训练后评测
    tracking_object/
      ImageSets/train.txt        # 同序列相邻帧对
      ImageSets/small_val.txt    # 0019 相邻帧对，供验证损失使用
      ImageSets/val.txt          # 验证集单帧列表，供推理评测使用
      training/{image_2,velodyne,calib,label_2}/
      training/{sample2frame,seq2sample}.txt
      conversion.json
```

图像和点云优先用 NTFS 硬链接复用，硬链接失败时复制。每个序列的跟踪 ID 转成全局唯一 ID，帧对不跨序列。划分直接读取 `JMODT/jmodt/config.py`：

- 训练：0001、0003、0004、0006、0013、0008、0009、0012、0015、0020。
- 验证：0000、0002、0005、0007、0010、0011、0014、0016、0018、0019。
- 验证损失默认子集：0019。
- 0017 按上游配置不属于上述训练/验证列表；转换器保留其格式文件，不擅自修改划分。

## 5. JMODT：训练前检查与两种训练方式

### 5.1 只检查，不启动训练

```powershell
& $py scripts\train_jmodt.py --check
```

它打印准确解释器和最终训练命令，检查初始化权重与训练列表是否存在。当前只有验证数据时退出码为 2，并提示先下载完整训练数据；这属于预期行为。它不等于完成网络前向/反向验证。

### 5.2 关联分支微调（默认）

双击菜单 4，或执行：

```powershell
& $py scripts\train_jmodt.py --mode finetune --epochs 50 --batch-size 1 --workers 0
```

冻结检测相关参数，训练 link/start-end 分支。默认初始化文件为已有 `JMODT/checkpoints/jmodt.pth`，即作者完整已训练模型；这是在作者模型上继续微调，**不同于论文从 EPNet 检测权重初始化后训练关联分支的设置**。如需要严格复现实验，另行准备兼容的 EPNet 初始化权重，并通过 `--checkpoint` 指定，加载时检查 missing/unexpected keys。

脚本的底层命令等价于：

```bat
python scripts\run.py --cwd JMODT python tools/train.py --data_root ../data/kitti_train --ckpt checkpoints/jmodt.pth --batch_size 1 --workers 0 --finetune --output_dir output/train_finetune_manual --set TRAIN.EPOCHS 50 TRAIN.TMAX 50 TRAIN.RELOAD_OPTIMIZER False
```

### 5.3 联合训练

双击菜单 5，或执行：

```powershell
& $py scripts\train_jmodt.py --mode joint --epochs 50 --batch-size 1 --workers 0
```

解除冻结，联合优化检测和关联分支。默认仍从作者权重初始化，并非从随机参数开始。底层命令与上例相同，但不带 `--finetune`。

当前脚本优先提供可继续训练的稳定初始化，不提供一个未经验证的随机初始化按钮。若研究从零训练，还需专门确认检测预训练、数据增强、损失与训练计划，不能把 warm start 结果写成从零训练。

### 5.4 参数选择

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--epochs` | 50 | 目标总 epoch；也设定学习率余弦周期 TMAX |
| `--batch-size` | 1 | 一个样本是相邻帧对；不等于一张图像；16 GB 从这个值起步 |
| `--workers` | 0 | Windows 默认主进程读数据，稳定后再尝试 2/4 |
| `--checkpoint` | 作者 jmodt.pth | 相对路径按当前调用目录解析，也可传绝对路径 |
| `--output` | 自动带时间戳 | 每次新训练独立输出，避免覆盖已有实验 |
| `--with-validation` | 关闭 | 开启每 epoch 的 small_val 验证损失；不是 MOTA/HOTA |
| `--resume` | 关闭 | 恢复模型、优化器和已训练 epoch，见下一节 |

默认学习率为 `2e-4`，权重衰减 `1e-2`，梯度裁剪阈值 1.0，来自配置文件。训练显存尚未实测；如 OOM，先关闭其他占显存程序，保留 batch size 1，不要把推理能跑通当成训练显存足够的证明。

## 6. 输出、停止与续训

输出目录类似 `JMODT/output/train_finetune_20261109_153000/`，包含：

- `launch.json`：这次启动的准确参数与初始化权重。
- `log_train.txt`：训练配置和日志。
- `tensorboard/`：事件文件，使用现有 TensorBoard 兼容工具读取。
- `ckpt/checkpoint_epoch_1.pth` 等：每个 epoch 结束保存模型、优化器和迭代状态。
- `ckpt/best_model.pth`：仅启用验证损失时按最小验证损失保存，不含完整续训状态，不能用它恢复优化器。

按 Ctrl+C 停止；从最近一个完整 epoch 的 checkpoint 续训，当前 epoch 未保存的进度会丢失。例如：

```powershell
& $py scripts\train_jmodt.py --mode finetune --resume --checkpoint 'JMODT/output/你的实验目录/ckpt/checkpoint_epoch_10.pth' --output 'JMODT/output/你的实验目录' --epochs 50 --batch-size 1 --workers 0
```

50 表示目标总 epoch，不是再训练 50 个。续训时保持 mode、batch size、是否验证和原计划 epochs 一致；新训练切换到已有非空输出目录会被拦截。恢复优化器要求使用 epoch checkpoint，不能用作者仅包含模型状态的文件冒充续训状态。

BAT 也支持追加这些参数：

```powershell
.\scripts\windows\03_train_jmodt_finetune.bat --epochs 1 --batch-size 1 --workers 0 --check
```

## 7. 训练后评测新权重

选项 8 和 9 从对应模式下已有 epoch checkpoint 的最新训练目录中，选择 epoch 最大的文件。启动时会打印所选路径。每次评估会创建独立的 `JMODT/output/eval_*` 目录。若要比较 50 epoch 的结果，先确认选中的是 `checkpoint_epoch_50.pth`。

也可以在完整训练格式准备好后，手动指定 checkpoint 来评测完整验证划分。

```powershell
& $py scripts\run.py --cwd JMODT python tools/eval.py --data_root ../data/kitti_train --ckpt output/你的实验目录/ckpt/checkpoint_epoch_50.pth --det_output output/你的实验目录/eval_det --output_dir output/你的实验目录/evaluation --tag trained
```

这使用 JMODT 自带检测与旧版跟踪评测器；评测日志中记录所用协议，不与 TrackEval 的数字混用。菜单 7 的样本脚本加载的是作者权重，不是你的新模型；它仅用于检查当前环境。

BiTrack 当前可使用已有作者权重运行：

```powershell
& $py scripts\run_bitrack_sample.py
# 已有完整检测与分割输出时可复用它们
& $py scripts\run_bitrack_sample.py --reuse-inference
```

以上未带 `--all-local` 的 Python 命令仍为 0000 模式。BAT 入口已默认加上该参数，处理全部完整本地序列。全本地模式的 `--reuse-inference` / `--reuse-detections` 仅在同一范围已生成完整缓存时使用；缺少任意所选序列的缓存会退出，需不带复用参数先运行一次。相同范围重复运行会重建同名跟踪结果。

## 8. BiTrack 各网络如果要自行训练，需要补齐什么

BiTrack 的跟踪器由运动滤波、匹配、双向轨迹合并和精修组成，无“训练跟踪器 epoch”步骤。需要训练的是提供输入的感知网络。

### 8.1 VoxelRCNN 检测器

参考 [OpenPCDet 官方工程](https://github.com/open-mmlab/OpenPCDet)的训练说明。完整步骤为：

1. 单独准备上游训练工程及其环境，记录 commit 和依赖；不要直接把其依赖覆盖当前已验证 `.venv`。
2. 准备所选检测训练集、标注、训练/验证划分以及上游要求的数据索引/GT database。KITTI object detection 与 tracking 的目录、划分不同，当前的 tracking 下载不能直接当作上游 object detection 数据目录。
3. 选择 VoxelRCNN 配置，核对类别 Car、体素尺寸、点云范围、输入通道、数据增强与验证序列隔离，再执行上游训练入口。
4. 用同一上游工程先完成检测评测并保存 checkpoint。
5. 把 checkpoint 的键名、层结构、spconv 权重布局转换为本仓库 `BiTrack/detection/voxel_rcnn/voxel_rcnn.py` 所需的 state_dict；本仓库未提供通用转换器，不能直接重命名文件代替转换。
6. 设置本机 `local.ini` 的 `det3d_ckpt` 为新文件，先验证严格加载与少量帧推理，再重新执行检测、分割、融合、跟踪与评测。

### 8.2 SpatialEmbedding 和可选 PointTrack

可参考 [SpatialEmbeddings 官方工程](https://github.com/davyneven/SpatialEmbeddings)及 [PointTrack 官方工程](https://github.com/detectRecog/PointTrack)。它们是相关方法的训练参考，不保证任意版本产出的 checkpoint 与这里的精简模型直接兼容。

1. 准备上游训练工程与独立环境，核对所用网络定义。
2. 准备实例分割监督；普通 tracking 的 `label_02` 只有目标框/身份等信息，不提供逐像素实例掩码，需要相应实例分割标注及上游预处理。
3. 配置训练/验证序列，训练 SpatialEmbedding 的空间嵌入、带宽与 seed 分支，使用上游评测验证分割质量。
4. 若启用外观嵌入，再准备跨帧实例身份样本，训练 PointTrack；本机默认 `use_embed=False`，默认 BiTrack 流程不需要训练 PointTrack。
5. 转换并验证 checkpoint 的 state_dict，分别设置 `seg_ckpt`、可选 `seg_emb_ckpt`，检查模型严格加载和真实帧输出。
6. 清理/隔离旧模型产生的检测、分割和融合缓存，使用新模型重新生成输入，再跑 BiTrack 跟踪与评测。

这里尚未引入上述上游训练工程、实例分割训练数据和权重转换逻辑。因此 BAT 只提供已验证的 BiTrack 作者模型推理，不伪造一个缺少实现的训练命令。

## 9. 本次修正与验证范围

### 下载过程中运行推理出现 FAILED

若报错路径以 `.png.part` 结尾，这是下载临时文件被当成图片读取。下载器在提取完成后把它重命名为 `.png`，旧分割脚本扫描到临时路径后再读取，可能出现 `FileNotFoundError`。这不是显存不足或 CUDA 编译失败。

已修正分割、图像尺寸统计和点云列表，只读取对应 `.png` / `.bin` 文件，并排序。菜单 6、7 的全本地模式会跳过未下载完整的序列，通过独立快照避免读取下载中的数据。旧的 `.part` 文件不要手动改名为正式图片。

已修正 JMODT 的 `--finetune` 反向布尔开关（现在带该参数才微调）、验证 DataLoader 解包、未开启验证时引用未初始化验证损失、AMP 梯度裁剪前缺少 unscale，以及续训学习率调度器 epoch 初始化。训练参数列表也改为可重复使用的列表，避免参数迭代器被优化器消费后无法裁剪梯度。

本次不会自动开始完整数据下载或长期训练。启动器会进行前置检查；完整模型训练和新权重质量没有被宣称为已验证。新生成的检查/训练记录放在 `artifacts/` 或对应实验输出目录，后续人工说明放在 `docs/`。

已执行 `scripts/check_training_tools.py`：用微型线性网络验证实际 Trainer 的 CUDA 梯度更新、开启/关闭验证集、epoch checkpoint 和 best_model 保存；另验证 BAT 在缺少完整训练数据时正确返回退出码 2。该检查不是 JMODT 网络训练或精度测试，记录在 `artifacts/training-tools-check.log`。
