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

## 7Scenes 位姿评测

填写 `configs/eval/7scenes_pose.yaml` 后运行：

```bash
bash cluster/submit_eval.sh --config-file /absolute/path/7scenes_pose.yaml
```

模板设置 `seven_scenes_split: all`，直接读取现有 `seq-*` 中的 RGB 和 pose，无需 TestSplit.txt，计算 `ate_m`、`rpe_translation_m`、
`rpe_rotation_deg`。每条序列一张 GPU，模板最多并行 2 条，无需深度预处理。
见 [7Scenes 位姿评测说明](../docs/EVALUATION_7SCENES_POSE.md)。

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

分布式默认行为已恢复到 main `3bdd61b`：`c10d` rendezvous，每节点一个 torchrun，
每 GPU 一个 worker。`train.sbatch` 与该 main 版本一致，不默认禁用 IB、不自动指定 NCCL 网卡。
训练使用原生 `_training_accelerator`，在数据索引后初始化；不额外手动绑定 CUDA，
不强制设置 `XFORMERS_DISABLED`。`--check-data` 仍可直接在 CPU 检查数据。

YAML 模板只列出节点数、卡数、CPU、时限等资源配置，不列出 NCCL/Gloo 和 rendezvous 覆盖字段。
省略这些字段即可默认关闭额外覆盖，沿用 main 的通信行为，无需显式填写 null。
外部环境已设置的 NCCL/Gloo 变量仍会继承，main 也是如此。
配置解析仍兼容旧字段；旧个人 YAML 若含此前的强制通信配置，删除这些字段即可恢复默认行为。

完整对照、修改来源和未验证范围见 [分布式审计](../docs/MAIN_DISTRIBUTED_AUDIT.md)。
