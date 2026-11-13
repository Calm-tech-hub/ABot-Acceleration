# 教师旧蒸馏损失与 refiner 后位姿监督审计

本报告核对代码中的实际计算，不把模型先累计输出位姿，等同于损失仅监督整段累计轨迹。
ABot 依据当前需求分支的基线 `2aefde8`；旧 Acc-Recon3R tmp 依据已使用过的 `3ebd33d`。
教师只提供停止梯度的监督目标，以下 KD 均优化学生。

## 当前 ABot 已有的末端特征 KD

源文件：`src/abot_accel/training/distillation.py`，`feature_loss`。
学生和教师的末端特征都是 `cat(h34,h35)`，教师特征 detach，两者用 FP32 计算损失。
前 5 个特殊 token 为组 A，其余图像 patch token 为组 B：

```text
E_g = mean((S_g - T_g)^2) / max(mean(T_g^2), 1e-6)
L_feature = (E_A + E_B) / 2
L_total = L_original_GT + feature_kd_weight * L_feature
```

每个 mean 同时对 batch×帧、组内 token、通道取平均。
这是以教师组内平均平方幅值归一化误差，不是先把每个 token 单位化，也不是 cosine loss。
两组各占一半，避免大量 patch token 淹没少量特殊 token。
当前已有实现只监督 backbone 最终输出，没有 camera decoder 输出 KD。
用户已确认此次两路特征监督沿用这种形式，外部损失系数尚未指定。

## 旧 tmp 的完整输出蒸馏

源文件：`distillation/losses.py`、`objective.py`、`pose_loss.py`，
系数依据 `configs/cluster_eleven.yaml`，而非 `distill_loss` 函数的备用默认参数。

```text
L_KD = L_point + L_log_depth
     + 2500 * L_rotation_adjacent + 1 * L_translation_adjacent
     + 0.1 * L_confidence_MSE + 0.02 * L_feature_old
     + 0.25 * L_teacher_multispan

L_total = gt_weight * L_GT + distillation.weight * L_KD
distillation.weight = 1.0
gt_weight 从 0.25 逐渐升至 1.0
```

| 项 | 代码实际形式 |
|---|---|
| 点云 | 有效教师点上的 L1，除以教师点长度（下限 0.1），用教师 sigmoid 置信度加权（置信度夹到 0.1–1） |
| 对数深度 | 有效点上的 `abs(log(max(z_s,0.01))-log(z_t))`，同样由教师置信度加权 |
| 相邻旋转 | 从 refiner 后累计位姿反算相邻变换，学生/教师旋转矩阵的元素 MSE |
| 相邻平移 | 除以教师相邻平移长度的 median（下限 0.01），再计算 Smooth L1，beta=1 |
| 置信度 | 学生与教师 sigmoid 置信度的 MSE；BCE 仅记录，不加入总损失 |
| 旧特征 | 每个 token 除以教师特征的通道 RMS（下限 0.1），再整体取 MSE；没有特殊/patch 两组等权 |
| 多跨度位姿 | 对跨度 1、4、8、16 分别组合变换后计算误差，再对跨度等权平均 |

多跨度项：

```text
Δ_s(i,d) = inverse(P_s[i]) @ P_s[i+d]
Δ_t(i,d) = inverse(P_t[i]) @ P_t[i+d]

L_teacher_multispan = mean_over_valid_d_in_{1,4,8,16}(
    5000/d^2 * mean((R_s(i,d)-R_t(i,d))^2)
    + SmoothL1(t_s(i,d)/m_d, t_t(i,d)/m_d, beta=0.1)
)
m_d = max(median(norm(t_t(i,d))), 0.05*d)
```

超过片段长度的跨度跳过，32 帧片段使用全部四种跨度。
旧 tmp 的特征项也是 point decoder 输入，即 backbone 最终特征；没有单独对齐 camera decoder 输出。
此处列明历史方案，并不表示此次重构自动加入全部旧输出蒸馏项。

## 当前 refiner 后 GT 损失究竟监督什么

源文件：`adjacent_pose_head.py` 的 `_compose` 和 `training/loss.py` 的 `CameraLoss._pairs/forward`。

先计算修正后的相邻变换，再累计：

```text
P[0] = I
P[t] = P[t-1] @ ΔT_corrected[t]
```

损失再从累计轨迹取相对变换：

```text
ΔP(i,j) = inverse(P[i]) @ P[j]
        = ΔT_corrected[i+1] @ ... @ ΔT_corrected[j]
valid pairs: 0 <= i < j < N, 1 <= j-i <= 11
```

所以当前监督包含单步和 2–11 步累计变换，先组合，再计算误差，最后加权平均。
它不是对每步相邻误差先计算 loss 再求和，也不是对整段轨迹只从首帧监督。

默认 GT camera 项（位姿的平移已按原有逻辑归一化及对齐）：

```text
L_camera = 100 * mean_pairs(Huber(t_pred,t_gt,delta=0.1))
         + mean_pairs(w_gap * rotation_geodesic_angle)
         + 1e-3 * L_rotation_residual_magnitude
         + 1e-3 * L_rotation_residual_smoothness
w_gap = gap^0.75 / mean_pairs(gap^0.75)
L_original_GT = L_original_point_and_normal + 0.1 * L_camera
```

平移 Huber 先对 XYZ 坐标平均再对 batch/帧对平均；平移不额外按跨度加权。

## 与首帧基准整段监督的区别

32 帧默认窗口帧对共有 `sum(32-d, d=1..11)=286` 个，包含 `10→21`、`20→31`，
但不直接包含 `0→12` 至 `0→31`。首帧基准监督则有 `0→1` 至 `0→31` 共 31 项。

| 方式 | 监督对象 | 直接覆盖的最长跨度 |
|---|---|---|
| 相邻帧 | 所有 `i→i+1` | 1 |
| 当前多跨度窗口 | 所有间隔 1–11 的帧对 | 11 |
| 首帧基准整段 | 所有 `0→t` | 31 |
| 全部帧对 | 所有 `i<j`，32 帧共 496 对 | 31 |

首帧基准项能直接惩罚相对于片段起点的长程偏差，但对中间锚点没有当前窗口那么密集；
窗口项密集约束各个局部片段，超过 11 帧的首尾累计误差只被间接约束。
若保留原损失并新增首帧累计项，两种约束可以并存，需给新增项独立权重。

CPU 数值核对：GT 三帧平移 `[0,1,2]`，预测 `[0,2,2]`。两步相邻误差分别为 +1、-1，
但 0→2 的累计平移完全正确；加入这个累计帧对后，帧对平均损失发生变化。
这验证“累计变换误差”不能替换成“相邻误差之和”。未运行 GPU 训练。
