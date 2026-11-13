# ABot 原生监督微调

目标：从现有删层＋线性补偿权重继续训练，先使用原生 GT 监督，不加入 ffRecon 的教师蒸馏损失。支持删除 4、8、12、16、18 层。

11 数据源与单 YAML 用法见 [11 数据集说明](ELEVEN_DATASETS.md)。新配置
`configs/train/finetune_16_mix11.yaml` 可直接用 `--config-file` 传入，旧 `--config` 仍兼容。

## 代码归属

```text
train.py                              训练入口
configs/train/waymo.yaml               可运行的单数据集示例
src/abot_accel/training/
  cli.py                              组装压缩模型、记录拓扑、调用原生训练器
  model.py                            初始化、压缩权重重载
src/abot_accel/compression/network.py   训练与推理共享删层和分 token 补偿
third_party/abot/abot_recon/training/
  config.py                           原生配置及数据集字段
  data.py / datasets/                  原生混合采样、读取、增强和 GT 准备
  loss.py                             原生几何、相机位姿等监督
  trainer.py                          原生优化器、梯度累积、混合精度、验证
  ema.py / checkpoint.py              EMA 与完整断点
```

来源是本机 `ffRecon-train/upstream/abot_recon/training` 中的 ABot 上游快照；该目录整体复制，训练模块逐文件保持一致，**没有复制 ffRecon 的 distillation 模块**。本地上游快照包含之前的数据接口和训练器修复，不声称它与某个官方 Git 提交逐字一致。来源及 SHA256 记录见 `training_source_manifest.json`。数据文件、权重不重复复制。

主模型仅增加训练所需的原生 FlexAttention 路径及一个默认不生效的 decoder 替换钩子。已有推理默认不启用 FlexAttention。

## 训练行为

本分支新增双路教师特征、refiner 前相邻 GT 和 refiner 后 11 帧帧对 GT 训练：
使用 `configs/train/finetune_16_mix11_teacher.yaml`，并保持 `freeze_rotation_refiner: true`。
完整损失、权重、冻结及提交说明见 [双路教师训练](TEACHER_SUPERVISION_TRAINING.md)。
下面的原生 GT-only 行为仍适用于旧模板；新训练不会由旧 YAML 自动启用。

- 分布式启动已恢复 main 的 c10d 和原生 Accelerate 初始化顺序；取消额外的 CUDA 绑定、
  xformers 禁用和 NCCL 默认强制策略。纯数据预检仍不要求 GPU，详见 [分布式审计](MAIN_DISTRIBUTED_AUDIT.md)。
- 先严格加载完整 ABot 权重，再载入对应预算的补偿矩阵，最后释放删除层参数。原层编号保留，因此 RoPE 和历史 KV 层号不发生错位。
- 并行训练前向真正跳过删除层；补偿按每帧的 special/patch token 分别计算，支持多帧、多样本。
- `trainable_scope: all` 冻结图像编码器，更新剩余 Transformer、原有补偿矩阵及预测头。`enable_confidence: false` 沿用原生默认，冻结置信度分支；若需监督置信度可打开。其他 scope 沿用原生语义，不保证补偿矩阵被更新。
- 使用原生 `Pi3Loss`、GT 坐标变换和尺度处理；相机监督的最大帧间隔等由原生 `loss` 配置控制。没有加入先前的 KD、多跨度教师监督或额外跳帧过滤。
- 每个训练片段以独立历史开始，采用因果 12 帧窗口；`data.num_frames` 是片段长度，`max_frames` 是位置编码容量，两者不同。
- `steps_per_epoch` 是每进程微批数，除以梯度累积次数才是每 epoch 尝试更新次数。混合加载器每次选择一个数据源，概率由其 `weight` 决定。

## 命令

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/env/abot-recon
cd /root/autodl-tmp/ABot-Acceleration
unset PYTHONPATH CUDA_VISIBLE_DEVICES
export ABOT_RECON_NO_TQDM=1

# 可先检查每个启用数据源的一个 batch，不使用 GPU。
python -u train.py --config configs/train/waymo.yaml --removed 18 --check-data

# 正式启动训练；终端显示原生训练进度，日志自动写入 output_dir。
python -u train.py --config configs/train/waymo.yaml --removed 18

# 单机多卡，示例 4 卡；每卡 batch_size 不变。
torchrun --standalone --nproc_per_node=4 train.py \
  --config configs/train/waymo.yaml --removed 18
```

本次没有启动上述正式训练。示例 20×800 是 ABot 默认训练时长，不是已验证的最佳微调时长；应根据实际训练数据规模确定。更换删除预算时也要更换 `output_dir`，防止串用断点。

## 多数据集

准备成原生加载器要求的目录，然后在 YAML 中添加数据源的 `root`、`weight`、`batch_size`、`num_workers`。未启用来源的 weight 为 0；注意原生默认 DL3DV、TartanGround 权重为 1，示例已显式关闭它们。

支持的配置键：`dl3dv`、`tartanground`、`tartanair`、`pointodyssey`、`spring`、`mvs_synth`、`dynamic_replica`、`uasol`、`arkit_hr`、`wildrgbd`、`unreal4k_seq`、`scannet`、`waymo`、`vkitti2`、`hypersim_seq`、`blendedmvs_seq`、`arkit`、`scannetpp_seq`。

例如在 Waymo 示例中追加一个已准备好的 TartanAir：

```yaml
data:
  tartanair:
    root: /你的数据根目录/TartanAir
    weight: 1
    batch_size: 1
    num_workers: 4
```

这是对示例 data 下字段的增补，不能用这段覆盖其他已配置字段。下载压缩包不等于准备完毕，目录格式见各 `datasets/*.py`。

Waymo 使用 `native/train` 目录及其 `invalid_files.h5`，不使用旧版 select `.pt` 数据。其他数据集尚未在本次逐一读取实测，接口可用性不代表实际数据已准备好。

## 验证与保存

原生在线验证目前固定使用 TartanGround 的 128 帧、stride 1/6 留出片段，报告原生验证 loss，不是 KITTI/VBR 的 ATE 评测。示例 `validation_enabled: false`；准备好 TartanGround 的 `root`、`eval_scenes` 并从训练排除这些场景后再开启。不要将测试集充当验证集。

每个 epoch 保存一次到 `output_dir/checkpoint-XXXX/`：

- `abot_recon.safetensors`：当前训练权重，包含补偿矩阵，不含删除层参数。
- `abot_recon_ema.safetensors`：EMA 权重。
- `compression.json`：删除区间、窗口及位置容量；必须与权重一起保留。
- `trainer_state/`、`ema.pt`、`training_metadata.json` 等：优化器、调度器、随机状态和恢复信息。

同一 output_dir 再次启动自动恢复完整断点；显式恢复可设置 YAML 的 `resume`。沿用原生 epoch 边界保存/恢复行为，不是任意 batch 精确重放。训练设置改变时默认拒绝静默恢复。

微调权重可以用现有视频帧推理入口读取：

```bash
python -u run.py --frames /你的帧目录 --output /你的推理输出目录 \
  --removed 18 --backend native \
  --checkpoint /你的训练输出/checkpoint-0020/abot_recon_ema.safetensors
```

微调权重暂只开放 native 推理；原有 optimized 后端及原权重的行为保留。不要使用旧的补偿文件覆盖微调后的补偿。

## 检查

```bash
python -m unittest discover -s tests -v
# GPU 冒烟：真实 Waymo 1×3 帧、280×504 分辨率、原生 loss 反向、参数更新、序列推理及严格重载。
ABOT_RECON_NO_TQDM=1 python -u tools/smoke_training.py
```

测试产生的临时权重自动清理，只保留小型检查报告。短片段检查证明链路可训练，不证明完整分辨率的显存需求或微调精度收益。

补充原生训练循环/EMA/自动恢复检查：`python -u tools/smoke_native_trainer.py`（两次实际更新，临时完整断点自动清理）。
# Restricted 64-frame recovery

## Continue the original all-scope run

`bash cluster/submit_finetune_18_continue.sh` selects
`configs/train/finetune_18_continue.yaml`: resume the complete `remove18_mix4/checkpoint-0020`
checkpoint and train through epoch 50 (30 additional epochs, up to 24,000 updates).
Keep the original GPU count; frames=32, accumulation=1, all scope, confidence frozen.
The optimizer and EMA are restored; an explicit new OneCycle schedule peaks at 3e-7.
Checkpoints 0021–0050 are written to the original `remove18_mix4` output directory.
The initial resume path is explicit. After an interruption, change `resume` to the
latest complete checkpoint from this continuation and set `resume_schedule: strict`
to preserve its schedule. Do not resubmit from 0020 over existing later checkpoints.
The full cluster checkpoint cannot be verified locally; verify it exists before submission.

Activate the cluster environment, then submit:

```bash
bash cluster/submit_finetune_18_pose64.sh
```

Choose 1 node and 8 GPUs for an effective batch of 32 sequences. Other GPU
counts are supported; effective batch = nodes × GPUs/node × 4.
The config is `configs/train/finetune_18_pose64.yaml`.

Only `compensation.*` and `camera_head.*` are trainable. The latter includes
the base pose predictor and rotation refiner. All retained backbone blocks,
camera/point decoders, encoder and confidence modules stay frozen, while
autograd still propagates through them to the compensation matrices.
Peak LR is 1e-6 for compensation and 3e-7 for the camera head/refiner.
No new loss or anchor penalty is added; native GT supervision is retained.

Each epoch has 800 micro-batches and 200 update attempts (accumulation=4).
Ten epochs give 2000 update attempts; skipped updates reduce the actual count.
Checkpoints are saved each epoch. EMA and raw weights are both exported.
Output: `/starmap/nas182/user/xwx1555005/abot_accel_finetune/remove18_pose64`.
Automatic resume only uses this new directory, not `remove18_mix4`.

64 frames do not enlarge the 12-frame attention window or the 11-frame
pose-loss pair span. Validation remains disabled until a supported held-out
split is configured. Evaluate saved checkpoints separately.
The training path uses activation checkpointing and FlexAttention. Restricted
parameter updates save optimizer/gradient memory, but gradients through frozen
layers still require activations. The 128-frame run exceeded cluster GPU memory;
gradient accumulation cannot fix a single-clip out-of-memory error.

## Camera decoder comparison

Run `bash cluster/submit_finetune_18_pose_decoder64.sh` to additionally train
`camera_decoder.*` at peak LR 3e-7. It uses
`configs/train/finetune_18_pose_decoder64.yaml` and the separate output directory
`/starmap/nas182/user/xwx1555005/abot_accel_finetune/remove18_pose_decoder64`.
All other training settings match the pose64 group. Both start from the same
original base weights and remove18 compensation, not a fine-tuned checkpoint.
The decoder group needs additional optimizer and gradient memory; confirm its
peak memory on the cluster. No extra losses or teacher are introduced.
