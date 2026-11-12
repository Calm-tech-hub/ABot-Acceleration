# 集群测速：微调 checkpoint + 工程优化

在原评测 conda 环境中，从登录节点运行：

```bash
cd /starmap/nas/workspace/xwx1555005/ABot-Acceleration-main
bash cluster/submit_benchmark.sh
```

按提示填写 checkpoint **目录**、连续图片目录（如 KITTI 的 `sequences/00/image_2`）、新的结果目录，以及 EMA/raw。节点和排除节点可留空。脚本默认申请一个独占节点上的一张 GPU，避免其他任务干扰；可能需要排队。

目前只支持与仓库 `pruned_16.json` 相同拓扑、12 帧窗口的删16层权重。checkpoint 目录需包含 `compression.json` 和 `abot_recon_ema.safetensors`（或 raw 的 `abot_recon.safetensors`）。沿用现有加载器，还需要项目原有的 `weights/pruned_16/` 校正文件。

日志命令由提交脚本打印：

```bash
tail -F logs/benchmark-任务编号.out
```

## 过程与结果

1. 在 GPU 节点编译原生 RoPE2D（已有编译结果会复用），确保两个后端使用相同的原生 CUDA 基准。
2. 两个独立 Python 进程依次运行同一 checkpoint：`native`（FlashInfer）和 `optimized`（现有工程优化）。不同时驻留两份模型。
3. 默认取前512帧，前64帧预热，后448帧计时。预热和正式测速各有一个进度条；第一次 CUDA Graph 捕获也会打印开始、完成信息。历史连续传递，不重复拼接视频。
4. FPS 是逐帧同步的模型 forward 墙钟时间，包含模型内 CPU 调度，排除读图、预处理、输入上传、输出下载与编译。进度条的整体 frame/s 包含这些操作，以最终 `fps` / `forward_fps` 为准。
5. 显存为预热后 PyTorch 的峰值 allocated/reserved，包含模型、KV、CUDA Graph 内存池、单帧输入和输出；不会把整个视频放到 GPU。它不是 nvidia-smi 的进程总显存，也不是模型加载阶段的峰值。

结果在所选目录：

- `summary.json`：两组 FPS、显存、加速倍数、输出差异。
- `native.json` / `optimized.json`：各后端详细结果。
- `protocol.json`：checkpoint SHA256、图片列表和计时口径。
- `*_samples.npz`：所有帧的位姿，以及3个采样帧的稠密输出，用于检查数值变化。

输出检查报告最大绝对差和 RMSE，不自动宣称质量等价。该优化包含 BF16 权重存储，微调权重需重新检查误差；不能把原始权重上的质量验证直接套用过来。此脚本不评估 GT 指标，不包含原版36层 ABot 的第三组对照。

手动在已分配 GPU 的终端运行时，可改变长度：

```bash
unset PYTHONPATH
source cluster/flashinfer_env.sh
python -u benchmark.py --checkpoint /path/to/checkpoint-0008 \
  --frames /path/to/sequences/00/image_2 --output /path/to/new_results \
  --warmup 64 --limit 512
```

首次使用需先完成原生 RoPE2D 编译；提交脚本自动执行。FlashInfer 和 CUDA Toolkit 路径沿用 `cluster/flashinfer_env.sh`。不修改训练逻辑或原 checkpoint。
