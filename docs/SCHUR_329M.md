# Sframe_rot80 原版 329M 与 mix11 训练

此分支提供原始 329M 初始化及两阶段训练入口。模型包含 328,812,698 个参数、39 个有效 Transformer 块。保留 12 层 ViT-B 编码器、20 个主干块，以及点云、相机和置信度分支中的 2、4、1 个块。编码器各层的 FFN 宽度见 [架构文件](../configs/schur_329m_arch.json)。初始化未包含后续的长跨度旋转补偿。

## 准备环境与初始化

在训练集群已有的 ABot PyTorch/CUDA 环境中操作。训练依赖见 [requirements-train.txt](../requirements-train.txt)。沿用 278M 的原版 1B 教师权重，由环境变量 `TEACHER` 指定。单独加载学生模型不需要教师。

```bash
git clone --branch feat/schur-vitb-329m --single-branch https://github.com/Calm-tech-hub/ABot-Acceleration.git
cd ABot-Acceleration
bash scripts/download_329m.sh
python tools/verify_329m.py --roundtrip
```

下载脚本使用 GitHub CLI，合并五片并核对完整 SHA-256。若训练集群不能访问 GitHub，可在其他机器下载 [Release](https://github.com/Calm-tech-hub/ABot-Acceleration/releases/tag/schur-vitb-329m-weights-v1) 的全部七个附件。把附件放入同一个目录，运行 `bash scripts/download_329m.sh /path/to/assets`。若检查点已存在，脚本只做校验。可省略 `--roundtrip` 来跳过 EMA 格式的临时写盘和重载。

- 文件为 `weights/schur_329m/vitb_39blk_329m.pt`，共 1,315,427,755 字节。
- SHA-256 为 `e87ab3fae3aff4f9070d3291db4d0915a1a17462bf0b756ba5962f1b0e00b786`。
- 使用原生 12 帧窗口、280 × 504 输入、逐序列全程 Sim(3) 对齐时，训练前参考 ATE 为 KITTI 00–10 平均 24.81 米、VBR 七条平均 64.16 米。训练后需重新评测。

## 数据与启动

使用 `feat/eleven-dataset-yaml` 的 `finetune_16_mix11.yaml` 数据块和采样比例。两阶段均为 11 个数据源，每个进程每步一段。路径可通过已有的 mix11 YAML 复用。`MIX11_YAML` 只读入 11 项 `data.<name>.root`，不会导入旧模型、训练参数、输出目录或调度配置。若没有该文件，请在两份阶段配置中填写实际根目录。默认相对路径从仓库根目录解析。

| 来源 | 相对采样权重 |
|---|---|
| ARKitScenes、ScanNet++、ScanNet | 各 20 |
| ASE | 60 |
| Waymo、KITTI-360 | 各 30 |
| VKITTI2、MatrixCity | 各 30 |
| DL3DV、TartanAir | 各 27 |
| WildRGBD | 6 |

KITTI-360、ASE、MatrixCity 使用米制 RGB-D 导出，根目录提供 `manifest.json` 和按序列保存的 `sequence.json`。MatrixCity 也支持分别放在 `aerial/` 和 `street/` 下的两套导出。KITTI-360 与 MatrixCity 使用正向采样，ASE 允许折返采样。相机姿态使用 OpenCV C2W，深度为相机 Z 方向深度。

```bash
export MIX11_YAML=/path/to/your/finetune_16_mix11.yaml
export TEACHER=/path/to/abot_recon.safetensors
CHECK_DATA=1 bash cluster/launch_train_329m.sh
```

先检查是否打印了全部 11 个来源的第一批数据及字段。在已分配 GPU 的计算节点上执行以下单机多卡命令。示例假定单节点 8 卡、有效批量 32。4 或 6 卡也可用 `NGPUS=4 EFF_BS=24` 或 `NGPUS=6 EFF_BS=24`。默认沿用调度器提供的可见设备，只有显式指定 `GPU_IDS` 才会覆盖它。请让有效批量可被进程数整除，否则沿用 278M 的向上取整累积规则。

```bash
NGPUS=8 EFF_BS=32 STAGE=1 bash cluster/launch_train_329m.sh

NGPUS=8 EFF_BS=32 STAGE=2 \
STUDENT_CKPT=outputs/finetune_329m_stage1/checkpoint-0020/abot_recon_ema.safetensors \
bash cluster/launch_train_329m.sh
```

[阶段 1](../configs/train/finetune_schur_329m_stage1.yaml) 冻结 ViT-B 骨干，更新桥接层、补偿层和下游可训练部分。默认 20 轮。[阶段 2](../configs/train/finetune_schur_329m_stage2.yaml) 解冻 ViT-B，编码器学习率默认 5e-6，减小蒸馏权重。默认 12 轮。两阶段均默认关闭置信度分支训练，保留对应参数。使用独立的阶段输出目录，并在同一阶段自动恢复最近的完整检查点。开启新试验时请通过 `OUTPUT_DIR` 指向新的目录。初次跑 32 帧若显存不足可设置 `NUM_FRAMES=24`。

多机训练可沿用目标集群的 torchrun 启动器，让各节点使用相同的共享目录。用 `train_329m.py` 作为入口，避免在多机启动器内嵌套单机 launcher。示例为阶段 1 的入口参数，分布式选项由集群提供。

```bash
train_329m.py --config configs/train/finetune_schur_329m_stage1.yaml \
  --student-ckpt weights/schur_329m/vitb_39blk_329m.pt \
  --arch configs/schur_329m_arch.json --stage 1 --teacher "$TEACHER" \
  --eff-bs 32 --encoder-lr 5e-6 --comp-lr 1.5e-5
```

## 加载训练后的模型

从仓库根目录运行，确保 `src` 在 Python 搜索路径中。可以把架构和 EMA 文件替换为单独的原始 .pt 路径来加载初始化。

```python
import sys
sys.path.insert(0, "src")
from abot_accel.compression.schur_329m import build_schur_329m

model = build_schur_329m(
    "configs/schur_329m_arch.json",
    weights_path="outputs/finetune_329m_stage2/checkpoint-0012/abot_recon_ema.safetensors",
    local_window_frames=12,
    max_frames=22000,
    enable_confidence=True,
    use_paged_kv=True,
    infer_mode="stream",
    device="cuda",
).eval()
```
