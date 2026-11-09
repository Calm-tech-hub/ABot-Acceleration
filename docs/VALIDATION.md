# 本次代码整理验证

日期：2026-11-07。本次验证目标是确认代码迁移没有改变已有实现；没有重新拟合补偿，也没有重新跑全量 KITTI / VBR 质量或速度评测。

## 新旧实现对比

使用 KITTI 04 前 32 帧，只做输出对比，不用于校准。每个实现重置历史后重复运行两遍，覆盖 12 帧窗口启动、KV 回收以及 CUDA Graph 的启动和稳态阶段。

对所有返回 tensor 的原始字节做 SHA256 比对，包含相机位姿、局部 / 世界点、置信度和递推相机状态，而非仅比较最终 ATE。

| 版本 | 新旧实现逐位一致 | 重置后重跑逐位一致 |
|---|---|---|
| 删 4 层，native | 通过 | 通过 |
| 删 8 层，native | 通过 | 通过 |
| 删 12 层，native | 通过 | 通过 |
| 删 16 层，native | 通过 | 通过 |
| 删 18 层，native | 通过 | 通过 |
| 删 16 层，optimized | 通过 | 通过 |

本次输入上，整理后的删 16 层 native 与 optimized 后端也逐位一致。这是本机、该输入与当前环境的实测结果，不代表所有硬件和序列都已覆盖。

逐帧摘要及来源模块路径位于 `verification/old_*.json`、`verification/new_*.json`；汇总见 `verification/migration_summary.json`。来源模块检查确认，新入口加载的是本目录内的 ABot 快照和正式模块，没有加载旧的实验实现。

## 权重与入口

- 22 个权重 / 元数据文件通过 SHA256 校验。
- 五档导出的特殊 token 与 patch token 矩阵逐元素等于对应原始 `.pt` 文件，保持 FP32。
- 原版 checkpoint 使用严格加载，未丢弃不匹配的 key。
- 已迁移文件的 17 个旧路径均为指向新文件的兼容软链接。
- 正式优化入口实际运行：32 帧、16 帧预热、每 16 帧保存一次点云。轨迹、俯视图、运行记录与两份点云文件均成功生成。
- CPU 配置 / 权重布局测试、Shell 语法检查通过。

## 可复查命令

```bash
cd /root/autodl-tmp/ABot-Acceleration
python tools/verify_weights.py
/root/autodl-tmp/env/abot-recon/bin/python -m unittest discover -s tests -v

source scripts/local_env.sh
export ABOT_RECON_ROPE2D_BACKEND=cuda ABOT_RECON_NO_TQDM=1
"$ABOT_PYTHON" tools/check_inference.py \
  --frames /root/autodl-tmp/datasets/kitti_odometry/dataset/sequences/04/image_2 \
  --removed 16 --backend optimized --limit 32 \
  --output /tmp/abot_reset_check.json
```

`check_inference.py` 使用 GPU，验证有限值和重置一致性，并输出各 tensor 的摘要；不输出可用于方法性能比较的 FPS。其输入路径可替换。

工程优化其他删层档位、其他图像尺寸、并行处理多条序列与跨硬件数值一致性未在本次验证范围内。
