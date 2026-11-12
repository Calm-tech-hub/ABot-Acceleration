# 11 数据集原生 GT 训练与 YAML 配置

核对基线：ABot-Acceleration `12d19563efdd27e3d6ca4a4573d267b590224b23`；参考
[Acc-Recon3R tmp](https://github.com/Calm-tech-hub/Acc-Recon3R/tree/3ebd33dfd5452e57b657bec6376573594a448747)。

## 接口补齐

原仓库已具备 DL3DV、Waymo、ARKitScenes、ScanNet++、WildRGBD、ScanNet、TartanAir、
Virtual KITTI 2 的加载接口。新增 KITTI-360、ASE、MatrixCity，三者默认关闭，避免影响旧配方。
它们现在统一写在 `data.kitti360`、`data.ase`、`data.matrixcity`；参考仓库原先将这三者
放在顶层 `prepared_data`，迁移时需要移动这三个配置块，其他八源仍放在 `data`。

新增读取器从参考提交的 `distillation/data.py::PreparedDataset` 迁入，继承本仓库
`MultiViewDataset`，继续使用原有图像增强、同步 RGB/深度/内参变换、反投影、GT 准备、
原生点与相机监督、优化器和 EMA。固定向前采样保留最小步长所需完整片段起点，ASE 复用公共折返采样器。
损坏 NPZ 的 `BadZipFile` 也进入原生有限次重取流程。

新配置显式设置 `feature_kd_weight: 0.0`、`feature_kd_teacher: null`，不创建教师。
默认删除 16 层、保留 20 层，训练保留层、线性补偿和原生预测模块，冻结 encoder；
confidence 分支按原有 `enable_confidence: false` 冻结。其他删层预算可直接修改 YAML 的 `removed`。

## 只传一个 YAML

复制 `configs/train/finetune_16_mix11.yaml`，填写所有根目录、权重与输出路径。在仓库根目录运行：

```bash
python train.py --config-file /absolute/path/train.yaml
```

`removed`、`weights_dir`、`pretrained`、`student_init`、`output_dir`、`resume`、`auto_resume`、
训练预算、帧数、尺寸、batch、worker、间隔、数据权重、学习率、增强、loss 和验证开关均可写入
这同一个 YAML。所有 `TrainConfig`、`DataConfig`、`LossConfig` 字段都可以显式覆盖。
`weights_dir` 决定补偿文件根目录；示例的 `pretrained` 用 `${weights_dir}` 插值指向基础权重。
相对路径以运行目录为基准。旧 `--config`、`--removed`、`--weights-dir`、`--check-data` 继续兼容，
命令行显式传入的后三项优先于 YAML。

将 YAML 的 `check_data` 改成 `true` 后，同一命令会逐源读取一批并打印样本数、帧数、
张量尺寸、字段、权重和归一化概率；不读取模型权重，不初始化 GPU 训练或构建验证集。
正式训练前恢复 `check_data: false`。也可临时使用 `--check-data`。

Slurm 无交互提交同一文件：

```bash
python cluster/submit_config.py --config-file /absolute/path/train.yaml --dry-run
python cluster/submit_config.py --config-file /absolute/path/train.yaml
```

资源写在 `cluster.nodes/gpus_per_node/cpus_per_gpu/time_limit/account/partition/exclude/python`。
分布式默认采用 main 的 `c10d` rendezvous；`cluster.rendezvous_timeout` 默认 null，保留 torchrun 默认超时。
NCCL 网络策略恢复 main：继承提交环境，环境未配置时由 NCCL 自行选择网卡和传输方式，不默认禁用 IB。
可在同一 `cluster` 下设置 `nccl_ib_disable/nccl_debug/nccl_socket_ifname/nccl_socket_family/gloo_socket_ifname`；
非 null 值覆盖环境，null 继承环境。完整规则见 [集群说明](../cluster/README.md)。
`account/partition/exclude: null` 时使用集群默认值，`python: null` 使用当前已激活解释器。
无需改旧脚本或输入交互参数。旧提交脚本仍可使用。

默认 **4 节点 × 8 卡 = 32 张卡，每卡 batch=1 条序列，全局 batch=32 条序列**，
`gradient_accumulation_steps: 1`，不做梯度累积。每条序列包含 32 帧，
因此每次参数更新全局使用 32 条序列、共 1024 张图像。这里的 batch=32 指全局序列数。
新示例沿用当前 ABot-Acceleration 微调预算和优化参数（20×800，峰值 LR 1e-6），
没有导入参考仓库的蒸馏、多跨度损失或三阶段调度。12 是注意力窗口长度，不是训练片段长度。
原生在线验证仍要求独立 TartanGround held-out 数据；示例关闭该验证。

## 数据目录与采样

已有七源沿用旧配置路径；WildRGBD、KITTI-360、ASE、MatrixCity 的 `/path/to/...` 需要替换。
所有路径都需要在目标机器确认，包括模板中沿用的 NAS 路径。这里使用预处理后的数据，不直接读取原始数据包。

三类新增源读取参考分支的统一导出：

```text
root/
  manifest.json                   # units: metres, sequences: [{name, num_frames, ...}]
  sequences/<name>/
    sequence.json                 # depth_type: camera_z, pose: C2W_OpenCV,
                                  # sampling: collection/forward, frames: [{basename, ...}]
    images/<basename>.jpg
    depths/<basename>.npy         # 米制相机 Z 深度
    masks/<basename>.npy          # bool，true 表示无效
    cameras/<basename>.npz        # camera_intrinsics (3×3), camera_pose (4×4)
```

MatrixCity 既接受上述单个导出根目录，也接受含 `aerial/`、`street/` 两个导出的父目录。
后一种读取两部分；序列和帧顺序使用 JSON 保留的原始顺序，不重新按文件名排序。

| 数据源 | YAML 名称 | 间隔/采样 |
|---|---|---|
| DL3DV | dl3dv | 1–20，现有读取器 |
| Waymo | waymo | 1–8，现有读取器 |
| ARKitScenes | arkit | 1；camera_only=true，仅相机监督 |
| ScanNet++ | scannetpp_seq | 1，现有读取器 |
| WildRGBD | wildrgbd | 1–4，现有读取器；使用 selected_seqs_train.json 布局 |
| ScanNet | scannet | 1–30，split=train |
| TartanAir | tartanair | 1–20，现有读取器 |
| Virtual KITTI 2 | vkitti2 | 1–5，现有读取器 |
| KITTI-360 | kitti360 | 固定向前步长 2–6，不重复 |
| ASE | ase | 折返步长 1–2，允许重复 |
| MatrixCity | matrixcity | 固定向前步长 1，不重复 |

## 之前与现在的数据占比

以下是仓库配置的采样概率，不代表已经完成的训练或数据量占比。
`MixedDataLoader` 每次选择一个来源读取一批，概率为 `weight / 所有启用源权重之和`，
不按数据集长度加权。当前模板所有来源 `batch_size=1`，因此也是期望序列占比；
有限训练步的实际次数会有随机波动。关闭某源（`weight: 0`）后，其余源自动重新归一化。

| 数据集 | 原四源：权重（占比） | 原六源：权重（占比） | 原七源：权重（占比） | 最初十一源（tmp）：权重（占比） | 当前平衡十一源：权重（占比） |
|---|---:|---:|---:|---:|---:|
| DL3DV | 0 | 0.7（17.50%） | 0.7（15.56%） | 8.96（20.41%） | 27（9%） |
| Waymo | 1（35.71%） | 1（25.00%） | 1（22.22%） | 5.38（12.26%） | 30（10%） |
| ARKitScenes | 0 | 0 | 0.5（11.11%） | 1.34（3.05%） | 20（6⅔%） |
| ScanNet++ | 0 | 0.5（12.50%） | 0.5（11.11%） | 3.81（8.68%） | 20（6⅔%） |
| WildRGBD | 0 | 0 | 0 | 2.91（6.63%） | 6（2%） |
| ScanNet | 1（35.71%） | 1（25.00%） | 1（22.22%） | 2.46（5.60%） | 20（6⅔%） |
| TartanAir | 0.5（17.86%） | 0.5（12.50%） | 0.5（11.11%） | 6.72（15.31%） | 27（9%） |
| Virtual KITTI 2 | 0.3（10.71%） | 0.3（7.50%） | 0.3（6.67%） | 6.27（14.28%） | 30（10%） |
| KITTI-360 | 0 | 0 | 0 | 2.02（4.60%） | 30（10%） |
| ASE | 0 | 0 | 0 | 2.69（6.13%） | 60（20%） |
| MatrixCity | 0 | 0 | 0 | 1.34（3.05%） | 30（10%） |

旧配方保留原值，不会自动变成十一源：

- 四源：`finetune_16_mix4.yaml`、`finetune_18.yaml` 及其继续训练/pose 配置，总权重 2.8。
- 六源：`finetune_16.yaml`（`submit_finetune_16.sh` 选择），总权重 4.0。
- 七源：`finetune_18_mix7.yaml`，总权重 4.5。
- 单源示例：`waymo.yaml` 为 Waymo 100%。
- 文件名含 `feature_kd_ddp` 的旧配置属于可选蒸馏配方，不作为本次 GT-only 配方。

最初十一源配方取自参考分支 `configs/cluster_eleven.yaml`，总权重 43.90，仅保留在表中供比较。
**当前配置已按用户提供的室内外、真实/合成分类改为平衡配方，总权重为 300**：

| 类别 | 数据集与各自占比 | 类别合计 |
|---|---|---:|
| 纯室内・真实 | ARKitScenes、ScanNet++、ScanNet 各 6⅔%（各 weight=20） | 20% |
| 纯室内・合成 | ASE 20%（weight=60） | 20% |
| 纯室外・真实 | Waymo、KITTI-360 各 10%（各 weight=30） | 20% |
| 纯室外・合成 | Virtual KITTI 2、MatrixCity 各 10%（各 weight=30） | 20% |
| 物体中心・真实 | WildRGBD 2%（weight=6） | 2% |
| 室内外混合・真实 | DL3DV 9%（weight=27） | 9% |
| 室内外混合・合成 | TartanAir 9%（weight=27） | 9% |

因此指定八源共占 **80%**：纯室内 40%、纯室外 40%，各自内部真实:合成均严格为 **1:1**。
同一域、同一真实/合成子组的多个数据集等分该子组权重。采用整数权重，室内三类真实来源
各占精确的 6⅔%，避免将三份 6.67% 加成 20.01%。其余 20% 为 2%+9%+9%。

这里平衡的是用户指定的来源类别。DL3DV、TartanAir 含室内外混合场景，未在加载器内再按场景拆分；
它们各自实际的室内外帧比例取决于数据内容。所有占比均为长期采样期望，未改成每批固定配额。
全体十一源的真实来源共 51%、合成来源共 49%；多出的 2% 真实来源来自 WildRGBD。

## 验证边界

新回归覆盖三个新源的真实临时 RGB-D 文件、MatrixCity 两种布局及原帧序、固定步长/折返、
掩码和内参缩放、原生 GT/loss/backward、坏 ZIP 重取和非法配置；并覆盖十一源配置/分发、
全部旧训练 YAML、单 YAML/旧 CLI 的独立进程数据检查以及 Slurm 命令构造。
十一源分发测试对已有原生源使用小型替代数据集；没有将其称为十一源真实数据验收。

本地没有目标服务器的真实数据和模型权重，未执行完整真实数据预检、GPU 训练或 Slurm 作业。
在服务器填写路径后，先运行 `check_data: true` 的单 YAML 预检，再提交训练。
