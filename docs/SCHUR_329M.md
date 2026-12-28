# Sframe_rot80 原版 329M 与 11 数据集训练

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

阶段 1 和阶段 2 都启用以下 11 个来源，总采样权重为 7.6。沿用 278M 的数据配置，并启用 Waymo 和 VKITTI2。TartanGround 和 Dynamic Replica 的权重为 0。每个进程每步读取一段。

| 来源 | 采样权重 |
|---|---|
| DL3DV | 1.5 |
| Waymo、TartanAir | 各 1.0 |
| ScanNet、ScanNet++ | 各 0.8 |
| BlendedMVS | 0.7 |
| ARKitScenes | 0.6 |
| Spring、WildRGBD | 各 0.4 |
| VKITTI2 | 0.3 |
| Unreal4K | 0.1 |

已有训练配置时，将 `DATA_YAML` 指向包含这 11 个数据集路径的 YAML。启动器只读取 `data.<name>.root`，不会修改本分支的采样权重、初始化、输出目录或优化参数。没有现成 YAML 时，可以直接修改两个阶段配置中的路径，并省略 `DATA_YAML`。默认相对路径从仓库根目录解析。

```bash
export DATA_YAML=/path/to/your/existing_train_config.yaml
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
