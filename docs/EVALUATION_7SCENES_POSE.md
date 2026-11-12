# 7-Scenes 相机位姿评测（ATE / RPE）

使用与 KITTI/VBR 相同的 `evaluate.py` 和 `cluster/submit_eval.sh`。
只读取 RGB 与相机 c2w pose，不需要深度、点云、TSDF 或配准预处理。

## 数据目录

```text
7SCENES_ROOT/
  chess/
    TestSplit.txt             # 可选；all 模式不需要
    TrainSplit.txt            # 位姿评测不读取
    seq-01/
      frame-000000.color.png
      frame-000000.pose.txt    # 4×4 c2w，平移单位 m
      ...
  fire/                       # 同样的结构
  heads/
  office/
  pumpkin/
  redkitchen/
  stairs/
```

YAML 的 `seven_scenes_split` 控制序列选择：

- `all`（模板默认）：读取七个场景目录下现有的全部 `seq-*` 子目录，无需划分文件。
  每个场景若只有 `seq-01`，则共评测七条；若有更多序列，也会全部评测。
- `test`：严格读取七个场景各自 `TestSplit.txt`，缺失文件则报错。
- `auto`（CLI 和未填写 YAML 时的默认）：七个场景都有划分文件时使用 `test`；
  全部没有时使用 `all`；仅部分场景有划分文件则报错，要求显式选择。

所有序列必须已解压。目录发现模式不会自动恢复或推断官方测试划分。
按帧号读取全部 RGB，stride=1；逐帧匹配同名 `.pose.txt`。
缺失 pose、非有限 pose、非连续帧号及重复 split 条目会报错，不静默删除帧。
`test` 模式的官方划分通常为 18 条测试序列、17,000 帧；`all` 的数量取决于实际目录。

## 集群提交

在已验证的 ABot 推理环境中安装 `requirements-eval.txt`。
YAML 提交还使用训练环境已有的 OmegaConf。
复制并填写 `configs/eval/7scenes_pose.yaml` 的路径、权重及资源设置，然后执行：

```bash
python evaluate.py --dataset 7scenes --seven-scenes-split all --root /absolute/path/7scenes \
  --checkpoint /absolute/path/checkpoint-0020 --output /absolute/path/new_results --check-data

bash cluster/submit_eval.sh --config-file /absolute/path/7scenes_pose.yaml --dry-run
bash cluster/submit_eval.sh --config-file /absolute/path/7scenes_pose.yaml
```

也可运行 `bash cluster/submit_eval.sh`，交互选择 `7scenes`，使用 `auto` 模式。
每条选定序列一个 Slurm 数组任务，各申请一张 GPU；模板最多并行 2 条。
提交前会检查 RGB/pose 并自动计算数组大小。`--dry-run` 不申请 GPU。
此入口加载原有微调导出的 EMA/raw checkpoint，使用对应 `compression.json`；
补偿矩阵直接从该导出权重加载，无需另放 `weights/pruned_16/compensation.safetensors`
或原始 ABot 大权重，见 [EVALUATION.md](EVALUATION.md)。

## 指标与输出

- 每条序列独立初始化 KV 和相机状态，不跨序列连续推理。
- 预处理、BF16 推理、SDPA/FlashInfer 选择均复用 KITTI/VBR。
- 每条完整序列单独做一次包含尺度校正的 Sim(3) 对齐。
- `ate_m`：对齐后位置 ATE RMSE，单位 m。
- `rpe_translation_m`：对齐后相邻帧相对位姿的平移 RPE RMSE，单位 m。
- `rpe_rotation_deg`：对齐后相邻帧旋转 RPE RMSE，单位度。
- `summary.json` 的 `macro` 是选定序列指标的算术平均，不按帧数加权，
  也不是先平均场景内序列再平均七个场景。`scenes` 字段沿用共用入口命名，计序列数。

Slurm 输出在 `scenes/chess_seq-XX/` 等目录中保存原始 `poses.npy` 和 `metrics.json`。
全部任务成功后生成 `per_scene.csv`、`summary.json`。
`protocol.json` 记录实际选择模式、数据路径、划分文件（all 模式为 null）、帧数、权重和对齐协议。
输出目录必须是新路径，避免混合不同运行结果。

## 恢复已有结果的汇总

每条序列先原子保存 `metrics.json`，然后尝试汇总。汇总使用唯一临时文件和原子替换，
不调用共享存储可能不支持的 `fcntl.flock()`。
如果旧版在 `OSError: [Errno 37] No locks available` 处失败，已有单序列结果可直接复用：

```bash
python evaluate.py --aggregate-only --dataset 7scenes --output /absolute/path/existing_results
```

该命令不读取数据、不加载模型、不重新推理，也不申请 GPU。
默认从已有 `protocol.json` 获取预期序列名单及数量；没有 protocol 时需显式提供
`--expected-scenes N`。只在所有预期序列的 `metrics.json` 都齐全时生成汇总，
数量不足会打印完成数并以非零状态退出，不把部分结果当成完整评测。

这是连续轨迹 ATE/RPE 评测，不是原始单帧重定位的 5cm/5° 成功率协议。
`all` 模式可能包括官方训练序列，结果不能标为官方 TestSplit 结果。
CPU 合成数据检查不代表真实 checkpoint 的集群 GPU 精度验证。
