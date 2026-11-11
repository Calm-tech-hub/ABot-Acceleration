# 7Scenes：原生 ABot 点云评测（集群）

这套入口直接调用 `third_party/abot_eval/mv_recon/eval.py`，原生数据加载、FOV 映射、点云对齐和指标函数均未改写。只适配本项目的压缩模型加载、Slurm 分场景提交与汇总。支持原版 ABot 权重和删 4/8/12/16/18 层的微调 checkpoint；删层拓扑从 `compression.json` 读取。微调权重加载沿用本项目现有方式，因此仍需对应的 `weights/pruned_16/compensation.safetensors` 或 `weights/pruned_18/compensation.safetensors` 初始化结构，随后被 checkpoint 内的训练后参数覆盖；此时不需要再加载原版大权重。

## 数据与口径

使用七个场景各自的 `seq-01`，逐帧推理，无跳帧。这是本仓库所复用的 ABot 原生 `7scenes-hs-paper` 配置，**不是官方重定位 TestSplit**。不要与其他划分的公开数字直接比较；原版和微调模型使用同一入口。

```text
/path/to/7scenes/
├── chess/seq-01/
│   ├── frame-000000.color.png
│   ├── frame-000000.depth.png
│   ├── frame-000000.depth.proj.png
│   └── frame-000000.pose.txt
├── fire/seq-01/
├── heads/seq-01/
├── office/seq-01/
├── pumpkin/seq-01/
├── redkitchen/seq-01/
└── stairs/seq-01/
```

`depth.proj.png` 是原生预处理将深度配准至 RGB 后的结果，不能把 `depth.png` 改名代替。若仅下载了原始数据，在具备 CPU 资源的节点执行一次：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u prepare_7scenes.py \
  --root /absolute/path/to/7scenes
```

该包装器原样运行原生 `datasets/preprocess/prepare_7scenes.py`，使用临时目录和临时遍历清单限定为七条 `seq-01`，不修改原始 TrainSplit/TestSplit。使用 7 个 CPU worker，不占 GPU；原生脚本会重新生成这七条序列的配准深度。

```bash
python evaluate_7scenes.py --root /absolute/path/to/7scenes --check-data
```

原生协议：RGB 按宽 504 缩放并居中裁剪/填充至 280 高；GT 保持原始分辨率；预测世界点图最近邻映射回可见 GT 区域；每条序列一次 Sim(3)，体素大小 `4/512 m`，刚性 ICP 阈值 `0.1 m`、最多 20 次。无额外置信度筛选、无回环。输入帧逐帧进入 GPU，完成的输出转到 CPU，网络计算未改动。

指标：Accuracy、Completeness、CD（单位米，越低越好），F1@0.05m、F1@0.25m（百分数 0–100，越高越好，主指标为 0.25m）。不把它当成 KITTI/VBR 的 ATE/RPE 评测。最终为七个场景的等权平均，缺失或失败场景不会被默默跳过并生成完整汇总。

## 环境

除原训练环境，还需要 Open3D、Hydra、rootutils、imageio、pandas、joblib、scikit-image、evo、OpenCV 等原生评测依赖。提交脚本会在申请 GPU 前检查数据和评测模块导入。

为了避免改动正在训练的环境，可在现有训练环境激活后建立独立评测虚拟环境（首次一次）：

```bash
python -m venv --system-site-packages "$HOME/venvs/abot-7scenes"
source "$HOME/venvs/abot-7scenes/bin/activate"
python -m pip install -r requirements-eval-7scenes.txt
```

它继承已有 PyTorch/CUDA，新增包安装在独立虚拟环境内。后续评测使用这个环境的 Python；不需要升级 PyTorch 或安装 FlashInfer。不能联网安装时，需要先在可联网机器准备匹配 Python/Linux 的依赖 wheel。

## 集群提交

从本项目根目录执行：

```bash
bash cluster/submit_eval_7scenes.sh
```

依次填写：

1. `finetuned`：填写 checkpoint 目录（含 `compression.json` 和 `abot_recon_ema.safetensors`）。`base`：填写原版 `abot_recon.safetensors` 路径。
2. 微调权重选择 `ema` 或 `raw`，默认 EMA。
3. 数据根目录：直接包含 `chess/` 等七个目录的 `7scenes/`。
4. 新的输出目录，例如 `/starmap/nas182/user/xwx1555005/eval/remove16_7scenes_epoch20`。
5. 后端默认 `sdpa`（现有 FP32 SDPA 回退，不导入 FlashInfer）；兼容环境可选 `flashinfer`。
6. 并行场景数默认 2，最多 7。每个场景申请 1 张 GPU；七条始终全部评测，只是分批运行。
7. 每场景 CPU 内存默认 64G：原生稠密评测会保存整条序列的点图，主机内存占用明显高于轨迹评测。64G 是初始申请值，尚未完成本机全长实测。
8. 时间上限默认 24 小时。
9. 排除节点默认 `node108`；输入 `none` 取消排除。
10. 指定节点可留空，也可填单个节点（如 `node110`）。不要同时指定又排除同一节点。
11. 是否保存配准点云 PLY，默认不保存。

原版和删层模型必须使用相同评测后端。每个数组任务遵守 Slurm 的 `CUDA_VISIBLE_DEVICES`，脚本不指定物理 GPU 编号，不修改训练任务。

## 看进度与结果

```bash
squeue -j JOB_ID
tail -f logs/eval-7scenes-JOB_ID_0.out
```

日志索引：0 chess、1 fire、2 heads、3 office、4 pumpkin、5 redkitchen、6 stairs。
先显示 GT 数据加载，随后 `7Scenes inference` 逐帧进度，最后原生对齐与点云指标；ICP/KD-tree 阶段主要使用 CPU，不是 GPU 卡住。

```text
OUTPUT/
├── per_scene.csv             # 七条全部成功后生成
├── summary.json              # 七条等权平均，最后完成的任务自动汇总
└── scenes/
    └── chess/
        ├── metrics.json      # 单场景成功标记与指标
        ├── protocol.json     # 权重 SHA256、模型类型、源码校验、后端
        ├── resolved_config.yaml
        └── native/abot_recon/
            └── 7scenes-hs-paper/
                ├── _all_samples.csv
                ├── runtime_manifest.csv
                └── ply/     # 仅开启 PLY 时
```

单场景手工运行（在已分配 GPU 的计算节点）：

```bash
python -u evaluate_7scenes.py \
  --checkpoint /absolute/path/checkpoint-0020 \
  --root /absolute/path/7scenes \
  --output /absolute/path/new_eval_output \
  --scene-index 0 --backend sdpa
```

脚本不会覆盖已存在的场景目录。失败后先查看日志、保留错误信息，再使用新的输出目录重新提交。只有完整七场景结果才会生成 `summary.json`。

## 验证范围

原生源码通过 SHA256 清单验证；合成数据 CPU 测试覆盖数据检查、原生 evaluator 完整调用、Sim(3) 指标、场景汇总。尚未在集群 GPU 上完成真实 checkpoint 的 7Scenes 全长评测，不能据此声称已验证速度、内存上限或真实模型精度。
