# 在已保存的 KITTI / VBR 轨迹上补测 ABot LC

`evaluate_lc.py` 默认用 329M。每条序列先复算原始 ATE，再用 ABot 的 SALAD 检索候选、同一版权重局部重推、稀疏位姿图优化，最后重新评分。仅候选片段进入 ABot。未检出回环时保留原轨迹。无需 KV 缓存或点云。

## 1. 先在 CPU 对照原分数

使用原推理环境。以下路径换成你那次评测的实际位置。直接传入包含 `scenes/` 的评测输出目录即可。

```bash
python -m pip install -r requirements-eval.txt
ROOT=/path/to/vbr
BASE=/path/to/329m_ep14_vbr
CKPT=/path/to/checkpoint-0014/abot_recon_ema.safetensors
OUT=/path/to/329m_ep14_vbr_lc

python -u evaluate_lc.py --dataset vbr --root "$ROOT" --poses "$BASE" --check-only
```

- VBR 父目录下应有 `campus_train0_processed_aligned/rgb/*.png` 和对应的 `camera_pose.txt` 等 7 条序列。KITTI 用 `--dataset kitti`，根目录包含 `sequences/` 和 `poses/`。
- 支持 `scenes/<序列>/poses.npy`、`<序列>.poses.npy`、`<序列>.npy` 或 `<序列>/camera_poses_noloop.npy`。VBR 序列名可带或不带 `_processed_aligned`。单条可用 `--scene campus_train0 --poses /path/to/poses.npy`。
- 必须是逐帧未对齐的相机到世界位姿，形状为 N×4×4 或 N×3×4。确认帧顺序和原评测一致。仅有平均分或已对齐轨迹时，需要先重新导出原始位姿。
- 核对无 LC 均值。329M 微调第 14 轮对应那次 VBR 应约为 55.34 m。若不一致，先检查数据版本、帧顺序、checkpoint 和 EMA/raw。

## 2. 准备回环依赖

在已有的 ABot 推理环境中使用 CUDA、FlashInfer、PyTorch、torchvision、OpenCV、SciPy、evo、PyPose 和 FAISS。已有可用 FAISS 时无需重复安装。可用下面的命令在联网机器准备缺失的依赖和模型。

```bash
python -m pip install pypose faiss-cpu
export TORCH_HOME="$PWD/.cache/torch"
PYTHONPATH=src python - <<'PY'
import abot_accel
from abot_recon.sparse_loop.assets import ensure_loop_assets
from abot_recon.sparse_loop.retrieval import _load_dinov2
ensure_loop_assets("checkpoints/loop/dino_salad.ckpt",
                   "checkpoints/loop/dinov2_vitb14_pretrain.pth", auto_download=True)
_load_dinov2("dinov2_vitb14")
PY
```

离线节点需要这两个权重文件以及 `$TORCH_HOME/hub/facebookresearch_dinov2_main/` 下含 hubconf.py 的 DINOv2 代码。把它们放在共享盘上，运行时设置同一个 TORCH_HOME。已有的权重目录可通过 `--loop-dir` 指定。

## 3. 在一张已分配的 GPU 上补测

```bash
python -u evaluate_lc.py --model 329m --dataset vbr --root "$ROOT" \
  --poses "$BASE" --checkpoint "$CKPT" --loop-dir checkpoints/loop \
  --output "$OUT" --resume
```

- 可直接传入对应的 .safetensors 文件。压缩模型也支持仓库配套的 .pt。传 checkpoint 目录时默认选 EMA，使用在线权重则加 `--raw`。若原输出含 protocol.json 中的 SHA256，会校验是否匹配。
- 可选 `--model 278m`、`--model 416m` 或 `--model 1b`。416M 使用 feat/schur-416m-compression 的架构及加载器，1B 使用官方原始权重。各模型须分别指定自己的原始轨迹、权重和输出目录。
- 单条测试可加 `--scene campus_train0` 或 `--scene 04`，与全量测试分开指定输出目录。续跑时使用相同参数和 `--resume`。输出目录不要与输入目录相同。
- 采用官方默认设置。检索使用与流式推理相同的 504×280 预处理，最多取 50 对候选，每端 10 帧。GT 仅用于评分。每条完整轨迹单独进行一次 Sim(3) 对齐，按序列等权汇总。

## 4. 查看结果

`summary.json` 中的 `macro.before_ate_m`、`macro.after_ate_m` 和 `macro.delta_ate_m` 分别为补测前、补测后和后减前的 ATE，单位米。差值为负表示改善。`per_scene.csv` 同时记录每条序列的 ATE、相邻 RPE、回环数量、各阶段耗时。LC 增量耗时不包含原序列初次推理，不能当作端到端 FPS。

`scenes/<序列>/` 保存 `camera_poses_loop.npy`、`metrics.json`、候选及回环边等调试文件。原始轨迹和权重不会改写。
