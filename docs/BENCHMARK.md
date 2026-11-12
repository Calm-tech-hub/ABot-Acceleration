# 集群测速：微调 checkpoint + 工程优化

在原评测 conda 环境中，从登录节点运行：

```bash
cd /starmap/nas/workspace/xwx1555005/ABot-Acceleration-main
bash cluster/submit_benchmark.sh
```

按提示填写微调 checkpoint **目录**、原版完整36层 ABot 权重文件（默认 `weights/base/abot_recon.safetensors`）、连续图片目录（如 KITTI 的 `sequences/00/image_2`）、新的结果目录，以及 EMA/raw。节点和排除节点可留空。脚本默认申请一个独占节点上的一张 GPU，避免其他任务干扰；可能需要排队。

目前只支持与仓库 `pruned_16.json` 相同拓扑、12 帧窗口的删16层权重。checkpoint 目录需包含 `compression.json` 和 `abot_recon_ema.safetensors`（或 raw 的 `abot_recon.safetensors`）。沿用现有加载器，还需要项目原有的 `weights/pruned_16/` 校正文件。

日志命令由提交脚本打印：

```bash
tail -F logs/benchmark-任务编号.out
```

## 过程与结果

1. 在 GPU 节点编译原生 RoPE2D（已有编译结果会复用），确保三个后端使用相同的原生 CUDA 基准。
2. 三个独立 Python 进程依次运行：`original`（完整36层原版 ABot + FlashInfer）、`native`（指定微调权重 + FlashInfer）、`optimized`（同一微调权重 + 工程优化）。全部在同一 Slurm 任务的同一张 GPU 上运行，不同时驻留多份模型。
3. 默认取前512帧，前64帧预热，后448帧计时。预热和正式测速各有一个进度条；第一次 CUDA Graph 捕获也会打印开始、完成信息。历史连续传递，不重复拼接视频。
4. FPS 是逐帧同步的模型 forward 墙钟时间，包含模型内 CPU 调度，排除读图、预处理、输入上传、输出下载与编译。进度条的整体 frame/s 包含这些操作，以最终 `fps` / `forward_fps` 为准。
5. 显存为预热后 PyTorch 的峰值 allocated/reserved，包含模型、KV、CUDA Graph 内存池、单帧输入和输出；不会把整个视频放到 GPU。它不是 nvidia-smi 的进程总显存，也不是模型加载阶段的峰值。

结果在所选目录：

- `summary.json`：三组 FPS、显存、相对原版的加速倍数及显存减少比例；输出差异只比较同一微调权重优化前后。
- `original.json` / `native.json` / `optimized.json`：各后端详细结果。
- `protocol.json`：checkpoint SHA256、图片列表和计时口径。
- `*_samples.npz`：所有帧的位姿，以及3个采样帧的稠密输出，用于检查数值变化。

输出检查报告最大绝对差和 RMSE，不自动宣称质量等价。该优化包含 BF16 权重存储，微调权重需重新检查误差；不能把原始权重上的质量验证直接套用过来。此脚本不评估 GT 指标。三组置信度输出分支必须一致，否则拒绝汇总。

手动在已分配 GPU 的终端运行时，可改变长度：

```bash
unset PYTHONPATH
source cluster/flashinfer_env.sh
python -u benchmark.py --base-weights /path/to/original/abot_recon.safetensors --checkpoint /path/to/checkpoint-0008 \
  --frames /path/to/sequences/00/image_2 --output /path/to/new_results \
  --warmup 64 --limit 512
```

首次使用需先完成原生 RoPE2D 编译；提交脚本自动执行。FlashInfer 和 CUDA Toolkit 路径沿用 `cluster/flashinfer_env.sh`。不修改训练逻辑或原 checkpoint。

## 主结果与消融区分

- `speedup_vs_original`：优化后微调模型 FPS / 完整36层 ABot FPS，作为主结果。
- `allocated_memory_reduction_vs_original`：相对原版的实际峰值显存减少比例（0.6 表示减少60%）。
- `reserved_memory_reduction_vs_original`：相对原版的峰值内存池减少比例。
- `compression_speedup_vs_original`：只压缩微调、未工程优化时相对原版的加速。
- `engineering_speedup_vs_pruned`：工程优化相对压缩微调基准的加速，即旧版 `speedup` 的含义。

重新提交时请选择新目录，让三组在同一次硬件分配下测量，不拼接历史结果。原版权重必须是完整 ABot 权重，不能填删层 checkpoint 或 compensation 文件。
