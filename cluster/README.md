# Slurm：删除18层模型微调

在集群登录节点激活已验证的共享训练环境，然后执行：

```bash
cd /starmap/nas/workspace/xwx1555005/ABot-Acceleration-main
bash cluster/submit_finetune.sh
```

脚本自动读取当前 Python 的绝对路径，并询问节点数、每节点 GPU 数和时限。
默认单机4卡、24小时；Account 为 `riemann`，Partition 为 `gpu_A6000_1`。
每节点申请 GPU 数×6 个 CPU，主机内存采用分区默认值。
这些默认值是资源申请值，不代表集群必定有足够资源；可通过 `sinfo` 查看。

代码、Python 环境、数据和权重必须在所有计算节点上以相同路径可访问。
提交前需要放好 `weights/base/abot_recon.safetensors` 和
`weights/pruned_18/compensation.safetensors`。
脚本继承激活环境及 CUDA 环境变量，不覆盖 Slurm 的 GPU 可见范围。

每个节点由 srun 启动一个 torchrun，每个 GPU 启动一个训练进程。
单机和多机使用相同脚本；多机要求节点间能通过分配节点的主机名通信。
不要在外面再套一层 torchrun，也不需要指定具体节点编号。

## 配置与输出

训练入口：`train.py --config configs/train/finetune_18.yaml --removed 18`。
当前配置每卡1条32帧片段，梯度累积1次；有效 batch 为参与训练的总GPU数。
20个epoch，每个800step，每个epoch保存一次；训练中验证关闭。

- 日志：`logs/finetune18-任务编号.out`，包含标准输出和错误。
- 权重和恢复状态：配置的 `output_dir`，当前为
  `/starmap/nas182/user/xwx1555005/abot_accel_finetune/remove18_mix4`。
- 检查点：`checkpoint-0001` 等，编号表示完成的epoch。

```bash
squeue -u "$USER"
tail -f logs/finetune18-12345.out
sacct -j 12345 --format=JobID,State,Elapsed,ExitCode
```

sbatch提交后可断开SSH。Ctrl+C退出tail不会停止训练。
停止任务用 `scancel 12345`；当前没有额外实现信号触发即时保存，
因此中途停止或超时后只能恢复到最近完整epoch检查点。

配置启用了 `auto_resume`，再次提交会自动恢复输出目录最新完整检查点。
续训保持原卡数和配置；重新开始一轮实验请换新的 `output_dir`。
不要同时向同一个输出目录提交两个训练任务。

本脚本只做启动适配，不改变原生训练、损失和断点保存逻辑。

## Seven-dataset remove18 fine-tuning

```bash
bash cluster/submit_finetune_18_mix7.sh
```

Uses `configs/train/finetune_18_mix7.yaml`: Waymo / ScanNet / TartanAir / VirtualKITTI2 /
ScanNet++ / DL3DV / ARKitScenes, weights 1 / 1 / 0.5 / 0.3 / 0.5 / 0.7 / 0.5.
32 frames, 20 epochs, 800 micro-steps per epoch, accumulation=1, peak LR=1e-6.
Original DINOv2 remains frozen; retained ABot blocks, compensation and geometric
heads train under the existing `all` scope. ARKitScenes retains the native
`camera_only=true` default. No existing configuration is overwritten.

Output: `/starmap/nas182/user/xwx1555005/abot_accel_finetune/remove18_mix7`.
This initializes from the original ABot + remove18 compensation, not an earlier
fine-tuned checkpoint. Auto-resume only searches this new output directory.

## 7Scenes 点云评测

```bash
bash cluster/submit_eval_7scenes.sh
```

复用原生 ABot 的七条 `seq-01`、Sim(3)+ICP 和 CD/F1 评测，支持原版与删层微调 checkpoint。每条序列一张 GPU，默认最多并行 2 条，可选 1–7。包含节点指定/排除、主机内存申请、SDPA/FlashInfer 选择、逐帧日志及全部成功后的自动汇总。

先准备 RGB 配准深度 `*.depth.proj.png`。完整步骤见 [7Scenes 评测说明](../docs/EVALUATION_7SCENES.md)。原 KITTI/VBR 提交入口不变。

## 单 YAML 无交互提交

填写 `configs/train/finetune_16_mix11.yaml` 的数据路径、模型路径和 `cluster` 资源配置后：

```bash
python cluster/submit_config.py --config-file /absolute/path/train.yaml --dry-run
python cluster/submit_config.py --config-file /absolute/path/train.yaml
```

该入口使用 YAML 中的 `removed`，不读取旧 `TRAIN_REMOVED` 环境覆盖值。
原交互式提交脚本仍兼容。接口、采样占比和目标机器预检步骤见
[11 数据集说明](../docs/ELEVEN_DATASETS.md)。

固定节点训练使用 `static` rendezvous，节点编号取 `SLURM_NODEID`，每节点一个 torchrun。
`cluster.rendezvous_timeout: 600` 控制启动 TCPStore 等待时间（秒）；旧 YAML 未写时也默认 600。
每个节点打印 `[launch]`，含主机、节点编号、每节点进程数、协调地址、后端和超时。

若遇到 `torchelastic/assigned_ranks/*` 的 60 秒等待超时，先更新本分支的配置类、
`submit_config.py`、`train.sbatch` 和 `launch_node.sh` 后重新提交。
静态启动配置不能修复不通的网络或已退出的节点；若仍失败，应检查完整作业日志的首个异常、
是否出现全部节点的 `[launch]`，以及各节点是否使用相同环境、卡数和可达的协调地址。

NCCL 网络配置迁入自 [Acc-Recon3R tmp 的 launch_node.sh](https://github.com/Calm-tech-hub/Acc-Recon3R/blob/3ebd33dfd5452e57b657bec6376573594a448747/cluster/launch_node.sh)
和同提交的 `train.sbatch`：多节点默认 `NCCL_IB_DISABLE=1`、`NCCL_DEBUG=INFO`，
batch 脚本导出完整节点列表；每个节点按到另一个节点的 IPv4 路由选网卡，
rank 0 以第二个节点为 peer，避免路由到自身选中 `lo`。自动选择拒绝回环和链路本地地址，
以 `NCCL_SOCKET_IFNAME="=<网卡>"` 精确匹配并默认使用 `AF_INET`，启动日志打印 peer、IP、源地址和网卡。
若已有非空 `NCCL_SOCKET_IFNAME`，直接沿用，跳过自动选择。

同一 YAML 可显式配置：

```yaml
cluster:
  nccl_ib_disable: 1
  nccl_debug: "INFO"
  nccl_socket_ifname: null
  nccl_socket_family: "AF_INET"
  gloo_socket_ifname: null
```

这些字段须并入现有 `cluster` 块。非 null 值覆盖提交环境中的同名大写变量；
null 或旧 YAML 缺省时继承提交环境，再由脚本应用上述 tmp 默认策略。
`nccl_socket_ifname: null` 且环境没有指定接口时才按路由自动选择，不假设所有节点网卡同名。
Gloo 网卡仅在明确填写时覆盖，不自动强制使用 NCCL 网卡。

保留本项目固定节点的 `static` rendezvous 和可配置启动超时；tmp 的蒸馏、阶段调度、
停止文件及 `latest.pt` 检查未接入当前原生 GT 训练器。实际跨节点 NCCL 仍需在目标集群验证。

训练入口会在加载模型模块前设置 `XFORMERS_DISABLED=1`，避免历史 DINOv2 模块导入
可选 xformers 时提前探测 CUDA；当前训练使用 SDPA/FlexAttention。
正式训练在数据索引构建前检查 CUDA 可见卡数，并以 `LOCAL_RANK` 绑定进程内的可见 GPU。
日志中的 `CUDA startup` 包含 hostname、全局/本地 rank、本地进程数、`CUDA_VISIBLE_DEVICES`、
PyTorch/CUDA 构建版本和可见卡数；`CUDA bound` 表示设备初始化成功。
每节点一个 task 启动 8 个 worker 时，该 task 必须能看到至少 8 张 GPU。
不会重写 Slurm 的 `CUDA_VISIBLE_DEVICES`，也不会把全局 rank 或物理 GPU 编号当成本地设备序号。
`check_data: true` 和 `--help` 不进行 CUDA 初始化。

若更新后仍报 `device < num_gpus`，请检查最早的 `CUDA startup` 和底层 CUDA 错误；
这时需要核对实际节点的 GPU 可见性、驱动/环境和 Slurm 资源映射，不能仅靠改变 NCCL 超时处理。
