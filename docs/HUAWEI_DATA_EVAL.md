# 自建视频数据评测：Shell + YAML

启动方式参考 `feat/official-abot-pose-eval` 的 `cluster/submit_eval.sh --config-file ...`：路径、后端和 Slurm 资源写入 YAML，Shell 负责启动。自建数据仍使用当前分支的微调权重加载器、CUDA 分页 KV 推理和原评测函数。

## 1. 更新和环境

```bash
cd /path/to/ABot-Acceleration
git fetch origin
git switch huawei-data-eval
git pull --ff-only
```

激活原来能运行 ABot 推理的环境，保留已有 torch、torchvision、CUDA、FlashInfer。若依赖不齐，可在继承该环境的独立 venv 安装：

服务器已有 pycolmap 3.10.0 可直接使用，不需要升级。相机模型名使用 3.10/4.x 共有的 CameraModelId.name，位姿兼容 cam_from_world 的属性和方法形式。

```bash
python -m venv --system-site-packages /path/to/custom-eval-env
source /path/to/custom-eval-env/bin/activate
python -m pip install -r requirements-eval-custom.txt
```

## 2. 编辑一个 YAML

模板为 `configs/eval/huawei.yaml`。将路径改成服务器实际路径，不能沿用 /path/to 占位符：

```yaml
root: "/data/custom_scene"
rgb: "${root}/export/images"
depth: "${root}/export/depth"
colmap: "${root}/export/sparse/0"
manifest: "/data/eval/huawei_reference.json"
checkpoint: "/data/checkpoint-XXXX/abot_recon_ema.safetensors"
output: "/data/eval/huawei_model_A"
backend: "flashinfer"
depth_kind: "z"
depth_factor: 1.0
local_gpu: null
cluster:
  account: null
  partition: null
  exclude: null
  cpus_per_task: 8
  time_limit: "24:00:00"
  python: null
```

- `colmap` 指向包含 cameras.bin、images.bin 的实际模型目录；若对应模型在 results/colmap/0，修改此项。
- `checkpoint` 是完整微调 .safetensors 文件，同级须有匹配的 compression.json。删层数自动读取。
- `manifest` 首次运行自动创建；存在时校验源目录、深度类型和转换因子后复用。比较另一权重时保留该路径，只改 checkpoint 和 output。数据内容本身变化后应生成新清单。
- `output` 必须不存在或为空目录，已有结果不会覆盖。
- `backend` 为 flashinfer 或 sdpa，二者都在 CUDA 上推理。
- `cluster.python: null` 使用启动时的 Python；必要时填写共享环境中可执行文件的绝对路径。
- account、partition、exclude 按集群实际资源填写；null 表示不传对应 sbatch 参数。
- `local_gpu` 只在 --local 模式生效，例如 "0"；null 继承当前 CUDA_VISIBLE_DEVICES。Slurm 作业始终保留调度器分配的 GPU，不应用此项。

## 3. 启动

以下命令均在仓库根目录执行。

预览 YAML 展开后的 Slurm 命令，不读数据、不提交作业、不使用 GPU：

```bash
bash cluster/submit_huawei_eval.sh --config-file configs/eval/huawei.yaml --dry-run
```

可选 CPU 预检：创建/校验清单并显示 RGB、位姿和几何帧数；不加载模型，不提交作业。该操作需要读取 TIFF 的权限和相应 CPU 时间：

```bash
bash cluster/submit_huawei_eval.sh --config-file configs/eval/huawei.yaml --check-data
```

正式提交单 GPU Slurm 作业：

```bash
bash cluster/submit_huawei_eval.sh --config-file configs/eval/huawei.yaml
```

作业在分配的节点上自动准备清单（存在则复用），随后运行 GPU 评测。一个作业内各视频顺序运行、独立重置历史，一次完成该自建场景的全部视频及汇总；不使用官方分支的标准数据集场景数组。日志为 `logs/huawei-eval-<jobid>.out`。

如果已在可用 GPU 节点，或服务器不使用 Slurm：

```bash
bash cluster/submit_huawei_eval.sh --config-file configs/eval/huawei.yaml --local
```

加 --local --dry-run 可预览直接运行的命令。不要在未分配 GPU 的集群登录节点执行 --local。

## 数据和评测口径

- 扫描实际文件名，按 basename 匹配 RGB、TIFF 和 COLMAP 图像。兼容大小写、_/- 和 .JPG.tif 等后缀；数字不同不模糊匹配，冲突时停止。
- 使用指定 COLMAP 模型的内参、畸变和 c2w，不解释 poseInfo.txt 中未定义的 scale、k。
- 默认 TIFF 为相机 Z 深度、单位先按米，与 RGB 具有相同完整视野及畸变关系。若为射线距离，设置 depth_kind: range；depth_factor 为数值转换因子。
- RGB、深度尺寸可以不同，但应为同一视野的缩放。仅宽高比相同无法证明这一点，导出器若单独裁剪/去畸变深度，需要相应像素映射适配。
- 按实际文件名末尾帧号之前的前缀划分视频。每视频重置历史；有 RGB 但缺深度或位姿的帧仍参与推理，几何评分只使用参考齐全且深度有效区域。
- 使用有限正深度和模型可见视野掩码。尚未解释 masks/ 编码，不自动启用语义掩码；比较方法需使用相同规则。
- RGB 沿用宽 504、中心裁剪/补边至高 280；预测世界点图经去补边和最近邻重采样映射回 TIFF 参考网格可见区域。
- 位姿：每视频一次 Sim(3)，ATE RMSE、相邻原始帧平移/旋转 RPE RMSE；不把参考缺口两端作为相邻帧对。
- 点云：使用直接世界点图 points，以 local_points[...,2] 判断预测有效性；参考点经 COLMAP 反投影生成。每视频一次 Umeyama Sim(3)，体素 4/512、刚性 ICP 阈值 0.1（最多 20 次），复用原点云评分函数。

## 输出

`output/summary.json` 汇总八项指标，各视频等权平均：

| 字段 | 含义 | 趋势 |
|---|---|---|
| ate_m | ATE RMSE | 越低越好 |
| rpe_translation_m | 平移 RPE RMSE | 越低越好 |
| rpe_rotation_deg | 旋转 RPE RMSE，度 | 越低越好 |
| accuracy | 预测到参考的平均最近邻距离 | 越低越好 |
| completeness | 参考到预测的平均最近邻距离 | 越低越好 |
| chamfer | 上述两种距离的算术平均 | 越低越好 |
| f1_0.05 | 阈值 0.05 的 F1，0–100 | 越高越好 |
| f1_0.25 | 阈值 0.25 的 F1，0–100 | 越高越好 |

还保存 protocol.json，以及每视频的 camera_poses.npy、metrics.json。距离按约定视为米。比较方法若合并多段视频，应先统一序列定义。自建数据结果不等同于官方 7Scenes 基准。

模型加载、逐帧推理在 GPU；反投影、FOV 映射、ATE/RPE、Sim(3)、ICP 和点云距离在 CPU。几何临时磁盘映射约每有效参考像素 25 字节，1064×448×252 全有效像素约 3.0 GB；对齐/ICP 另需数 GB CPU 内存。成功后删除临时数组，失败时保留供排查。

## 自检和限制

```bash
python tests/test_huawei_launcher.py -v
python tests/test_abot_custom_eval.py --repo . -v
```

自检覆盖 YAML 校验/插值、参数边界、Shell 语法及 wrapper dry-run、准备清单和复用、本地显卡选择和 Slurm 分配保留，以及原有 COLMAP、几何和指标 CPU 检查。

尚未在真实 Slurm 集群或实际自建数据与 checkpoint 上运行 GPU 评测。原有 abot_custom_eval.py prepare/evaluate 命令仍可直接调用。
