# 官方 ABot-Recon 位姿对比评测

该分支只保留官方模型推理依赖、位姿评测、Slurm 提交、配置和 CPU 验证。
支持 7-Scenes、KITTI、VBR。直接读取原版 `abot_recon.safetensors`，
不需要训练 checkpoint 目录、`compression.json`、补偿矩阵或训练代码。

## 模型与比较口径

官方源码固定为 [amap-cvlab/ABot-Recon main 6e3b2e1](https://github.com/amap-cvlab/ABot-Recon/tree/6e3b2e1257464a74dfceff22eb33190bd228276e)。
`third_party/abot/source_manifest.json` 保存保留文件的 SHA256。
模型构造、参数、数学运算、预处理及权重加载源码保持原样；唯一兼容性调整是
捕获可选 FlashInfer 导入时的版本错误，让显式 SDPA 仍可用，改动与上游校验值记在 manifest 中。
显式选择 flashinfer 时，依赖不可用仍报错。
使用官方 `ReleasedABotReconModel` 构建原版网络，并通过官方
`load_model_checkpoint()` 严格加载 safetensors；完整保留 36 个 decoder block。
不使用删层模型类或工程优化后端，回环关闭。

数据读取、指标计算、无文件锁汇总来自原比较分支提交 `2aefde8`，
来源和文件校验保存在 `protocol_source.json`。

- RGB 分辨率 504×280，宽度缩放与居中裁剪/填充使用官方预处理。
- 全序列、stride=1、BF16，每条序列独立重置 KV 和相机状态。
- 与当前删层评测相同的逐帧 `_forward_frame_paged` 调用，完整预测头仍执行，
  只保存位姿，不评测点云/深度。
- `backend: sdpa` 使用相同 paged KV 可见范围及 FP32 SDPA 回退；
  `backend: flashinfer` 使用 FlashInfer，必须已配置可用版本，不自动切换后端。
- 每条序列单独一次 Sim(3) 对齐，允许尺度校正。
- `ate_m`：位置 ATE RMSE（m）。
- `rpe_translation_m`：相邻帧平移 RPE RMSE（m）。
- `rpe_rotation_deg`：相邻帧旋转 RPE RMSE（度）。
- `summary.json` 为序列等权平均，不按帧数加权，也不先对场景内序列求平均。

这是官方权重在本仓库统一协议下的结果；本协议关闭回环，不能直接称为论文报告值。
原版和删层模型应使用相同数据目录、序列选择、后端和指标版本。

## 环境

激活现有的 ABot 推理环境后安装评测依赖：

```bash
python -m pip install -r requirements-eval.txt
```

官方测试环境为 PyTorch 2.5.1 / torchvision 0.20.1；此 requirements 不自动替换
已有 PyTorch/CUDA。`sdpa` 不需要 FlashInfer，`flashinfer` 需要已有兼容环境。
无需额外安装训练、Open3D 或点云评测依赖。

## 数据目录

```text
7SCENES_ROOT/chess/seq-01/frame-000000.color.png
7SCENES_ROOT/chess/seq-01/frame-000000.pose.txt
# 其余 fire, heads, office, pumpkin, redkitchen, stairs 同样布局

KITTI_ROOT/sequences/00/image_2/*.png     # 00..10
KITTI_ROOT/poses/00.txt                  # 00..10

VBR_ROOT/campus_train0_processed_aligned/rgb/*.png
VBR_ROOT/campus_train0_processed_aligned/camera_pose.txt
```

VBR 读取 campus_train0、campus_train1、ciampino_train1、colosseo_train0、
diag_train0、pincio_train0、spagna_train0 共七条 `_processed_aligned` 序列。

7-Scenes 的 `seven_scenes_split: all` 读取七个场景下已有的全部 `seq-*`，
无需 TestSplit.txt；若每个场景只有 seq-01，就评测七条序列。
`test` 严格读取官方 TestSplit.txt；`auto` 在划分文件全部存在时选 test、
全部缺失时选 all，部分存在时报错。all 的结果不标为官方 TestSplit 结果。
缺失 pose、非有限 pose 和不连续帧号均报错，不静默删除帧。

## Slurm 提交

修改 `configs/eval/7scenes_pose.yaml` 中 `checkpoint`、`root`、`output` 及资源配置：

```yaml
checkpoint: "/absolute/path/to/official/abot_recon.safetensors"
dataset: "7scenes"
seven_scenes_split: "all"
root: "/absolute/path/to/7scenes"
output: "/absolute/path/to/new_official_results"
backend: "sdpa"
```

然后在项目根目录执行：

```bash
bash cluster/submit_eval.sh --config-file configs/eval/7scenes_pose.yaml --dry-run
bash cluster/submit_eval.sh --config-file configs/eval/7scenes_pose.yaml
```

每条序列一个数组任务、一张 GPU，模板最多并行 2 条。
KITTI/VBR 分别使用 `configs/eval/kitti_pose.yaml`、`configs/eval/vbr_pose.yaml`。
也可直接运行 `bash cluster/submit_eval.sh`，按提示填写原版权重文件路径。
代码、解释器、数据和权重须在计算节点相同路径可访问，output 必须是新目录。

只检查数据、不加载模型：

```bash
python evaluate.py --dataset 7scenes --seven-scenes-split all \
  --checkpoint /absolute/path/abot_recon.safetensors \
  --root /absolute/path/7scenes --output /absolute/path/new_results --check-data
```

## 结果与恢复汇总

`scenes/<序列名>/poses.npy` 保存未做评测对齐的预测 c2w。
同目录 `metrics.json` 保存三个指标。`protocol.json` 保存官方源码版本、
权重 SHA256、数据目录、帧数、序列列表和评测协议。
全部序列成功后生成 `per_scene.csv` 和 `summary.json`。

**汇总不使用文件锁**：每个序列原子保存自己的 metrics.json；
完整且不可变的指标快照通过唯一临时文件和原子替换发布汇总，
不会调用 flock。结果不足时不生成完整汇总，其他存储错误仍明确报错。

已有单序列结果时可在登录节点恢复汇总，无需 GPU、数据读取或再次推理：

```bash
python evaluate.py --aggregate-only --dataset 7scenes --output /absolute/path/existing_results
```

默认从 protocol.json 读取预期序列列表；没有该文件时提供 `--expected-scenes N`。

## 验证范围

CPU 合成数据检查覆盖官方严格 safetensors 加载、完整 36 层拓扑、
指标与协议校验、数据读取、Slurm 提交预览及并发无锁汇总。
尚未在集群上用完整官方 checkpoint 完成真实 GPU 全序列评测，不能据此报告模型精度或速度。

官方源码和模型许可证见 `third_party/abot/`。本分支不附带权重和数据。
