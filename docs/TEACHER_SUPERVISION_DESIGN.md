# 双路教师特征监督与 refiner 前后 GT 监督：需求对齐

状态：需求分析，尚未修改训练、模型和损失实现。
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
   都会受到整个链的影响。具体 GT 帧对范围待确认。

同一 RGB 输入和增强结果提供给学生与教师；教师冻结、eval、无梯度。
默认继承现有学生 encoder 冻结方式；其余模块的训练范围若需改变，应显式配置。
这些是拟采用的执行语义，教师身份和初始化权重仍需确认。

## 当前实现的缺口

- `src/abot_accel/training/distillation.py` 只支持最终 backbone 特征 KD，且构建教师时删除
  `camera_decoder`。新实现必须保留教师 camera decoder，并允许在得到两路特征后提前返回，
  避免为特征监督计算教师的点云 head 和位姿 head。
- `network.forward(return_features=True)` 目前只暴露 `backbone_features`，不暴露 camera
  decoder 输出；需要增加训练用返回值，保持现有评测默认输出兼容。
- 原生 `configure_trainable_scope(..., "all")` 会重新将非 encoder/非 confidence 参数设为
  可训练，因此不能只在构造模型时冻结 refiner；训练范围设置也必须明确排除该模块。
- 当前 `CameraLoss` 只从修正后的 `camera_poses` 计算 GT 位姿损失，默认帧对距离为 1–11；
  没有独立的 raw adjacent GT 项，也不等同于对全部 32 帧相对于首帧的累计轨迹监督。
- 当前 PointLoss 会归一化/缩放预测位姿的平移，但不会同步修改 raw adjacent 状态。
  新的两路 GT 位姿监督必须采用一致的尺度处理，不能直接混用归一化后的累计位姿和
  未归一化的 raw 位姿，也不能未经说明为两路各拟合一套尺度。

拟定损失结构：

```text
L = λ_backbone * KD(cat(h34_s, h35_s), cat(h34_t, h35_t))
  + λ_camera_feature * KD(camera_hidden_s, camera_hidden_t)
  + λ_raw_pose * GT(raw_adjacent_s, GT_adjacent)
  + λ_accumulated_pose * GT(accumulated_s, GT_accumulated)
  + 原有其他监督项（保留范围待确认）
```

## 实现前需要确认

1. **权重来源：** 教师是否为未删层的原版 ABot-Recon，以及教师 checkpoint 路径？
   学生从原版权重加线性补偿开始，还是从已有微调 checkpoint 开始？
   refiner 默认冻结学生初始化后已经加载的权重，不自动替换成另一套教师 refiner 权重。
2. **累计 GT 范围：** 对 32 帧片段内首帧到所有后续帧监督，还是沿用现有任意帧对
   距离不超过 11 的监督，或者指定其他累计跨度？这几种不是同一个目标。
3. **旧监督的保留范围：** 原有点云/深度、法线 GT，以及 refiner 残差幅度/平滑正则是否保留？
   confidence 当前关闭，默认继续关闭。
4. **特征损失和权重：** 是否沿用当前教师能量归一化 MSE，并对前 5 个特殊 token 与图像
   patch token 两组等权？两路 KD、raw pose 与 accumulated pose 的权重分别如何设置？
   位姿项是否继续沿用现有平移/旋转损失形式与相对权重？所有系数将放入 YAML。

## 对齐后的实施与验证范围

- 扩展训练专用特征/位姿返回值，接入双路教师监督和两路 GT 位姿监督。
- 修正训练范围设置，确保 refiner 参数始终冻结，同时测试下游 GT 损失能回传至 camera
  decoder、基础位姿 head 和保留 decoder/补偿矩阵。
- 测试教师无梯度、同形输入两路 KD 为零、首帧 raw identity 不计入损失、32 帧累计范围、
  尺度一致性，以及新的 loss 配置在保存/恢复 checkpoint 时被检查。
- 保留现有数据比例和已验证的 main 风格通信逻辑，不混入另一轮通信策略修改。
- 当前阶段没有运行训练或 GPU 验证；具体 loss 公式和配置值在用户答复后确定。
