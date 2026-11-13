# 双路教师特征与冻结 refiner 的 11 数据集训练

工作分支：`feat/teacher-dual-feature-pose`。
新配置：`configs/train/finetune_16_mix11_teacher.yaml`。旧 GT-only 配置仍可使用，默认行为不变。

## 最终结构

- 教师为原始未删层 36 层 ABot，默认 checkpoint 通过 `${pretrained}` 指向原版权重；
  eval、所有参数冻结、前向 no_grad。教师只计算 encoder、完整 decoder 和 camera decoder，
  不运行点云/置信度预测 head 或 camera head/refiner。
- 学生从原版权重和原线性补偿初始化，保留原层号 34、35；首次训练不使用旧微调 checkpoint。
- `cat(h34,h35)` 与教师末端特征对齐，camera decoder 输出特征也与教师对齐。
  两路均为教师能量归一化 MSE，前 5 个特殊 token 与图像 patch token 两组等权，各乘 0.02。
- 原 encoder 继续冻结；保留 decoder、补偿矩阵、camera decoder、基础位姿 head 和点云分支按
  `trainable_scope: all` 训练。
- rotation refiner 的 `camera_head.rot_correction.*` 参数始终冻结，排除在优化器和默认
  trainable-only EMA 之外；每个 epoch 切回 train 后，refiner 会再次设为 eval。
  它的可微前向仍执行，GT 梯度可通过冻结模块的输入回到上游。
- raw 相邻位姿直接接受 GT 监督，首帧 identity 排除；refiner 后沿用距离 1–11 的帧对。
  32 帧片段中 raw 有 31 项，refined 有 286 个帧对。没有新增首帧到末帧求和项。

## 实际损失及权重

```text
L = L_original_point_and_normal
  + 0.02 * L_backbone_feature + 0.02 * L_camera_feature
  + L_raw_pose + 0.25 * L_refined_window_pose
  + 1e-4 * L_refiner_residual_magnitude
  + 1e-4 * L_refiner_residual_smoothness

L_pose = 2500 * mean((R_pred - R_GT)^2)
       + SmoothL1(t_pred / m, t_GT / m, beta=1)
m = max(median(norm(t_GT)), 0.01)
```

raw 分支使用 `inverse(GT[t-1]) @ GT[t]`；refined 分支使用
`inverse(P[i]) @ P[j]` 与对应 GT 比较，`1 <= j-i <= 11`。
每一分支在其有效帧对和 batch 上取平均，不对首帧基准全轨迹求和。
两个分支的平移先复用原 PointLoss 的同一次归一化和预测尺度对齐；上式的 `m` 仅为 GT
运动量归一化，不是再分别拟合两套学生到 GT 的尺度。

旋转 2500、平移 1、特征 0.02 来源于旧 tmp 的基础蒸馏配置；refined 的外部 0.25
沿用旧多跨度项外部系数。这里将基础误差核用于 GT，并改成用户最终确认的 1–11 帧对，
不照搬旧教师多跨度项的 `1/4/8/16` 采样和 `5000/span^2` 内部公式。
原生 `native` 模式仍保留原来的 geodesic/Huber 损失，供旧配置使用。
新模式采用矩阵 MSE/Smooth L1，不能把两种模式的 loss 数值直接作同尺度比较。

新配置 `camera_weight: 1`，因此 refiner 正则系数写成 `1e-4`；这与原先
`camera_weight: 0.1` 乘内部正则 `1e-3` 的最终有效系数相同。
未额外引入旧 tmp 的点云/深度/置信度输出 KD 或 GT warmup；点云/法线使用原生 GT 监督。
confidence 仍关闭。总损失保护阈值、学习率和数据配置均沿用已有训练设置。

## 配置与提交

复制新模板，填写原版权重、补偿目录和各数据根目录；保持独立的 `output_dir`。
默认 4 节点×8 GPU、每卡一条序列、梯度累积 1、每序列 32 帧、全局 batch 32。
数据占比不变，排除节点仍是 `node108,node110,node162,node114`。未改动 Slurm/NCCL 逻辑。

```bash
python cluster/submit_config.py --config-file /absolute/path/finetune_16_mix11_teacher.yaml --dry-run
python cluster/submit_config.py --config-file /absolute/path/finetune_16_mix11_teacher.yaml
```

重点字段：

```yaml
student_init: null
resume: null
auto_resume: false
feature_kd_weight: 0.02
camera_feature_kd_weight: 0.02
feature_kd_teacher: ${pretrained}
freeze_rotation_refiner: true
loss:
  camera_pose_loss: dual_teacher
  camera_max_pair_distance: 11
```

两路 GT 模式会拒绝 `freeze_rotation_refiner: false`。不能直接用旧 GT-only YAML 启动来期望
自动开启新目标；应使用新模板。新训练从原版权重启动，不直接完整续训旧 GT-only checkpoint。
之后可用当前目标自己的完整 checkpoint 按原方式续训。

## 断点和日志

完整恢复计划会记录两路 KD 系数、教师路径、refiner 冻结标记、训练范围、片段长度及损失配置；
默认严格续训会拒绝静默更换这些目标。checkpoint 的普通和 EMA 导出都保留冻结 refiner 权重。

启动日志打印 `Rotation refiner frozen; parameters excluded from the optimizer.`。
`output_dir/metrics.jsonl` 中记录：

- `train/kd`、`train/kd_camera`：两路未加权特征损失；`train/kd_weighted`：加权 KD 总和。
- `train/raw_pose_loss`、`train/refined_pose_loss`：两路 GT 位姿项（包含内部旋转/平移系数）。
- `train/raw_pose_pairs`、`train/camera_pairs`：32 帧时分别为 31、286。
- `train/rot_corr_mag_loss`、`train/rot_corr_smooth_loss`：保留的 refiner 正则项。
- `train/skipped`、`skip_reason`：原有非有限数/过大 loss/梯度保护；仍需在服务器观察。

## 本地验证

CPU 测试覆盖实际网络 forward 的两路返回、教师裁剪后提前返回、原生 adjacent/refiner head、
冻结参数的优化器/EMA 排除、通过冻结 refiner 的上游梯度、两路位姿尺度一致、31/286 帧对、
YAML 校验，以及真实原生训练循环的 checkpoint 保存、epoch 边界中断和严格恢复。
合成训练恢复后共执行 8 次更新，普通/EMA 导出的 refiner 权重均与初始化逐元素完全相同。
双进程 CPU/Gloo 冒烟也通过：双路 KD、冻结 refiner、梯度累积、普通/EMA 导出及续训，
完成 6 次参数更新。它使用小型合成 GT 目标，不等同于完整大模型的多卡实测。

```bash
python -m pytest -q tests/test_teacher_supervision.py
python tests/ddp_feature_kd_smoke.py --processes 2
```

这些是 CPU 合成检查；未使用真实数据和完整大模型执行目标集群 GPU/32 卡训练，
不据此声称显存、速度或收敛已得到验证。
