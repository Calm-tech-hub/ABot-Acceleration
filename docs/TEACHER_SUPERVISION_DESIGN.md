# 双路教师特征监督与 refiner 前后 GT 监督：需求对齐

状态：已按最终确认实现双路特征 KD、refiner 前相邻 GT 和 refiner 后 11 帧帧对 GT。
用户最终要求已改回 11 帧帧对，不采用首帧到末帧的损失求和。
实现和启动步骤见 [新训练说明](TEACHER_SUPERVISION_TRAINING.md)。
工作分支：`feat/teacher-dual-feature-pose`。
基于 `feat/eleven-dataset-yaml` 的 `2aefde8b553491ad77e9ce31f1995875de1c2234`；
保留已有 11 数据集、YAML 提交入口及当前分布式启动行为。

## 已明确的要求与代码对应

1. **decoder 最终特征对齐教师。** 以原始零起始层号 34、35 的输出拼接
   `cat(h34, h35)` 为监督点，即实际传给任务 decoder 的最终 `backbone_features`。
   删层模型已强制保留这两层。当前 large 模型通道数为 2048。
2. **camera decoder 输出特征也对齐教师。** 监督 `camera_decoder(hidden, xpos=pos)` 的
   输出，位置在 camera head、基础相邻位姿和 rotation refiner 之前，通道数为 512。
3. **冻结学生 rotation refiner。** 对应 `camera_head.rot_correction`
   (`TemporalRotationRefiner`)。冻结参数，但保留经过它的可微前向；不能用 `no_grad()`
   或对输入/输出整体 `detach()`，否则会截断新 GT 累计位姿损失对上游的部分梯度。
4. **GT 监督 refiner 前的逐帧基础相对位姿。** 对应
   `camera_state["raw_adjacent_rel_poses"]`。GT 为
   `inverse(GT[t-1]) @ GT[t]`；首帧 identity 不作为真实运动样本。
5. **GT 监督 refiner 后的多帧累计位姿。** 模型目前将修正后的相邻变换逐帧相乘得到
   `camera_poses`。refiner 只修正相邻旋转，平移仍来自基础相对位姿预测；累计旋转和平移
   都会受到整个链的影响。最终采用 `1 <= j-i <= 11` 的帧对损失并取平均。

用户已确认：教师为未删层原版 ABot，学生从原版权重和线性补偿初始化，
不从已有微调 checkpoint 开始；保留原有监督；沿用当前特征归一化 MSE 形式。
同一 RGB 输入和增强结果提供给学生与教师；教师冻结、eval、无梯度。
默认继承现有学生 encoder 冻结方式；其余模块的训练范围若需改变，应显式配置。
refiner 冻结原版初始化的权重。教师路径通过配置指定或复用原版 pretrained 路径。

## 基线缺口及本次处理

- 基线 `src/abot_accel/training/distillation.py` 只支持最终 backbone 特征 KD，且构建教师时删除
  `camera_decoder`。新实现保留教师 camera decoder，并允许在得到两路特征后提前返回，
  避免为特征监督计算教师的点云 head 和位姿 head。
- `network.forward` 新增 `return_camera_features`，保持现有评测默认输出兼容。
- 训练范围设置明确排除 refiner，每个 epoch 恢复训练模式后仍将它设为 eval；
  双分支 GT 模式还会拒绝关闭 `freeze_rotation_refiner` 的 YAML。
- 新 `dual_teacher` 位姿模式加入 raw adjacent GT，并保留修正后 `camera_poses` 的 1–11 帧对。
- PointLoss 对 raw adjacent 和 refined poses 采用相同的归一化，再复用同一次尺度对齐。

拟定损失结构：

```text
L = λ_backbone * KD(cat(h34_s, h35_s), cat(h34_t, h35_t))
  + λ_camera_feature * KD(camera_hidden_s, camera_hidden_t)
  + λ_raw_pose * GT(raw_adjacent_s, GT_adjacent)
  + λ_accumulated_pose * GT(accumulated_s, GT_accumulated)
  + 原有其他监督项（保留）
```

## 最终确认

1. **GT 范围：** refiner 前相邻帧；refiner 后恢复为距离不超过 11 的帧对平均。
2. **特征系数：** 教师能量归一化 MSE，特殊/patch 两组等权，两路各 0.02。
3. **位姿系数：** 使用旧 tmp 基础位姿误差核，旋转矩阵 MSE 系数 2500、归一化平移
   Smooth L1 系数 1；raw 外部系数 1，refined 帧对外部系数 0.25。
4. **旧监督：** 保留原有点云/法线 GT，refiner 残差正则的最终有效系数保持每项 1e-4。

教师旧蒸馏损失及 refiner 后 GT 帧对范围的公式核对见 [损失审计](TEACHER_LOSS_AUDIT.md)。

## 对齐后的实施与验证范围

- 扩展训练专用特征/位姿返回值，接入双路教师监督和两路 GT 位姿监督。
- 修正训练范围设置，确保 refiner 参数始终冻结，同时测试下游 GT 损失能回传至 camera
  decoder、基础位姿 head 和保留 decoder/补偿矩阵。
- 测试教师无梯度、同形输入两路 KD 为零、首帧 raw identity 不计入损失、32 帧的 286 个窗口帧对、
  尺度一致性，以及新的 loss 配置在保存/恢复 checkpoint 时被检查。
- 保留现有数据比例和已验证的 main 风格通信逻辑，不混入另一轮通信策略修改。
- 已执行 CPU 合成训练及 epoch 中断/恢复检查；目标 GPU/32 卡训练尚未验证。
