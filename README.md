# ABot-Acceleration

ABot-Recon 的**删层＋线性补偿**正式推理代码。工程优化作为独立后端开启，两者共用原版权重、删层配置、补偿矩阵和输入预处理。

## 目录

```text
ABot-Acceleration/
├── run.py                         # 统一入口：图像帧目录 → 轨迹、俯视图、可选点云
├── configs/                       # 删 4 / 8 / 12 / 16 / 18 层的固定配置
├── src/abot_accel/
│   ├── compression/               # 删层、分 token 线性补偿；不依赖 engineering
│   ├── engineering/               # KV 内存、CUDA Graph、并行输出头、RoPE 等
│   ├── model.py                   # 共享加载器，通过 backend 选择执行方式
│   ├── inference.py               # 共用预处理与逐帧推理
│   └── visualization.py           # 轨迹俯视图
├── weights/
│   ├── base/abot_recon.safetensors # 一份完整的原版 ABot 权重
│   ├── pruned_04/                 # 各档 compensation.safetensors
│   ├── pruned_08/
│   ├── pruned_12/
│   ├── pruned_16/
│   ├── pruned_18/
│   ├── intervals/                 # 原始拟合结果及拟合元数据，供追溯
│   └── manifest.json              # 权重校验和、旧路径映射
├── third_party/abot/              # 本地 ABot 源码快照及许可证
├── scripts/                       # 启动与编译命令
├── tools/                         # 权重校验工具
├── docs/                          # 解耦方式、验证范围
└── verification/                  # 本次迁移验证记录，不是新一轮质量评测
```

## 两种执行方式

| 后端 | 做什么 | 已整理的档位 |
|---|---|---|
| `native` | 原执行方式＋删层＋线性补偿 | 删除 4、8、12、16、18 层 |
| `optimized` | 同一压缩模型＋已经采用的工程优化 | 删除 16 层 |

这里 `16` 表示**删除 16 层，保留 20 层**。不是保留 16 层，也不是学生蒸馏权重。工程优化没有新的学习权重，因此不再复制一套 checkpoint；其他档位尚未接入并验证工程优化后端。

| 删除层数 | 删除区间（原始层号，从 0 开始，包含两端） | 保留层数 |
|---:|---|---:|
| 4 | 12–14、16 | 32 |
| 8 | 9–14、16–17 | 28 |
| 12 | 5–6、8–17 | 24 |
| 16 | 5–6、8–21 | 20 |
| 18 | 3–6、8–21 | 18 |

每个删除区间用一个线性映射代替。特殊 token 和图像 patch token 各使用一个 FP32 补偿矩阵。五档配置沿用已有实验结果，此次整理没有重新拟合或调整选层。

## 在本机运行

已经配置好本机的 `scripts/local_env.sh`，无需重新安装环境。下面两条命令分别演示优化前、优化后；将输入换成实际图像帧目录。

```bash
bash /root/autodl-tmp/ABot-Acceleration/scripts/run.sh \
  --frames /path/to/rgb_frames \
  --removed 12 --backend native \
  --output /root/autodl-tmp/outputs/abot_acceleration/example_pruned12

bash /root/autodl-tmp/ABot-Acceleration/scripts/run.sh \
  --frames /path/to/rgb_frames \
  --removed 16 --backend optimized \
  --output /root/autodl-tmp/outputs/abot_acceleration/example_pruned16_optimized
```

终端显示加载图像和逐帧推理进度。默认预热 64 帧，随后清空历史，从第一帧重新运行；预热不写入结果。首次优化运行可能编译 CUDA 扩展并建立 CUDA Graph。

可选参数：

- `--limit 64`：只运行前 64 帧。
- `--save-dense-every 10`：每 10 帧保存一次原始点云与置信度；`1` 保存每帧，`0` 不落盘。所有设置都实际执行完整预测头。
- `--warmup-frames 0`：跳过预热。
- `--weights-dir /path/to/weights`：指定另一个完整权重根目录。

输出包括 `camera_poses.npy`（C2W）、`trajectory_top_view.png`、`run.json`，以及可选的 `geometry/*.npz`。点云不做额外置信度过滤。俯视图使用模型原始尺度，未对齐任何真值。

`run.json` 的耗时包括输出搬运和可选落盘，**不是纯 forward 测速**。比较方法速度时应沿用原来统一的测速协议，不将此入口的耗时混入历史 FPS 表。

## 边界与迁移

当前正式入口固定为已经使用的单序列、BF16、12 帧窗口、504×280 图像、完整预测头、无回环。输入图像按原 ABot 的 resize/crop 逻辑处理，按文件名自然排序。整个序列预加载到 GPU，长视频会额外占用输入显存；没有加入之前撤回的预取或工作区缩减方案，也没有量化。

复制到其他机器时，复制**整个项目目录及 weights**。本项目不依赖旧的 `acc-research/experiments`、`outputs` 或 `baseline/ABot-Recon` 代码路径。`scripts/local_env.sh` 仅是本机环境配置，需要在新机器改写，或删除它后激活合适环境运行 `python run.py ...`。环境与 CUDA 扩展说明见 [ENVIRONMENT.md](docs/ENVIRONMENT.md)。

本次已将实际权重文件移入 `weights/`，旧路径仅保留兼容软链接；旧实验脚本仍能使用它们。模型不是五份全量重复文件，而是**一份原版权重＋五档补偿权重**。

详见 [代码职责](docs/ARCHITECTURE.md)、[迁移验证](docs/VALIDATION.md)。许可证沿用 [third_party/abot](third_party/abot/) 中的原始声明。

## 原生监督微调

新增 `train.py`，复用本地 ABot 上游的多数据集读取、GT 准备、监督损失和训练器。训练时真正执行删层与可训练线性补偿，支持 4/8/12/16/18 层预算。配置、单卡/多卡命令、验证限制及微调权重推理见 [训练说明](docs/TRAINING.md)。

支持 Acc-Recon3R `tmp` 分支的全部 11 个数据源，包括新增的 KITTI-360、ASE、MatrixCity
预处理导出接口。使用 `python train.py --config-file configs/train/finetune_16_mix11.yaml`，
路径、删层预算、训练参数和可选 Slurm 资源均可写入同一 YAML；该配方仅使用原生 GT 监督。
完整用法、目录格式与四/六/七源到十一源的采样占比见 [11 数据集说明](docs/ELEVEN_DATASETS.md)。

## 自建视频数据评测

`abot_custom_eval.py` 从实际 RGB、TIFF 深度和 COLMAP 二进制模型生成帧对应清单，
再加载微调 checkpoint，逐视频执行流式推理，计算 ATE、两项 RPE 和五项点云指标。
在 `configs/eval/huawei.yaml` 填写路径和资源后，运行
`bash cluster/submit_huawei_eval.sh --config-file configs/eval/huawei.yaml` 提交单 GPU 作业；
加 `--local` 可在当前显卡直接运行。数据预检、依赖及完整运行命令见
[自建数据评测说明](docs/HUAWEI_DATA_EVAL.md)。

## 删 18 层权重下载

[remove18-weights-v1 Release](https://github.com/Calm-tech-hub/ABot-Acceleration/releases/tag/remove18-weights-v1) 提供基础权重与分 token 线性补偿，共 9 个分片（每片不超过 512 MiB）。这是校准后的 `b18_c03_typed`，不是微调权重。下载、SHA256 校验和合并步骤见 Release，恢复到 `weights/base/` 与 `weights/pruned_18/` 后即可运行 `--removed 18`。

### Optional: terminal-feature distillation (DDP)

See [configuration, launch and verification](docs/FEATURE_KD_DDP.md).
The student uses native single-GPU/DDP training and EMA; the frozen original
teacher provides only terminal features. There is no FSDP training path.

### 删16层：六数据集原生监督训练

[权重下载与启动说明](docs/FINETUNE_16.md)。运行
`bash cluster/submit_finetune_16.sh`；仅GT监督，不加载教师。
