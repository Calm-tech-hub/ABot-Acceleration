# ABot 自建视频数据评测

适用源码：`Calm-tech-hub/ABot-Acceleration` 的 `feat/eleven-dataset-yaml`，本地核对版本 `2aefde8b553491ad77e9ce31f1995875de1c2234`。

仓库根目录的 `abot_custom_eval.py` 提供两个命令：CPU 数据预检与清单生成，以及流式 GPU 推理和评分。自检位于 `tests/test_abot_custom_eval.py`，新增依赖位于 `requirements-eval-custom.txt`。

## 当前处理约定

- 从实际磁盘文件和 COLMAP 模型读取文件名，不手工填写示例帧名。
- 使用指定 COLMAP 模型的位姿、相机参数和畸变模型。`poseInfo.txt` 不作为输入，不解释或应用其 `scale`、`k`。
- TIFF 默认为相机 Z 深度、单位米、与 RGB 具有相同完整视野及畸变关系；同一组比较模型使用相同清单。若确认是沿射线距离，准备时改用 `--depth-kind range`。
- RGB 与 COLMAP 的分辨率可以不同，但应是同一视野的缩放；深度也按这一约定解释。仅宽高比相同并不能证明这一关系；脚本会检查尺寸，无法从文件内容自动证明导出器是否单独裁剪、去畸变了深度。
- 文件匹配使用 basename，兼容大小写、`_` 与 `-`，支持 `.JPG.tif`、`.tiff` 等后缀；日期、数字不同不会模糊匹配。发生多个文件对应同一键时停止，避免悄悄选一个。
- 逐帧序号取文件名末尾数字，之前的部分作为视频序列名。不同视频前缀分别重置历史、分别对齐。末尾没有帧号则停止并报告实际文件名。此约定适合截图中的 `VID_日期_时间-帧号.jpg`。
- 有 RGB 但缺少深度/参考位姿的帧仍参与推理；几何评分仅使用 RGB、深度、参考位姿都齐全且深度有效的区域。RPE 只使用原始帧号连续的参考帧对。
- 不自动启用 `masks/`，因为尚未确认其编码含义；当前统一使用有限正深度和模型可见视野掩码。若基线使用额外掩码，需要双方同步加入同一掩码。

## 1. 环境

在服务器切换到评测分支，并激活原来能运行 ABot 推理的环境，保留原有 torch、torchvision、CUDA、FlashInfer 版本：

```bash
cd /path/to/ABot-Acceleration
git fetch origin
git switch huawei-data-eval
```

若依赖尚未安装，可在继承该环境的独立 venv 内安装以下 CPU 评测依赖，避免改变训练环境：

```bash
python -m venv --system-site-packages /path/to/custom-eval-env
source /path/to/custom-eval-env/bin/activate
python -m pip install -r requirements-eval-custom.txt
```

## 2. 准备实际路径

下面所有 `/path/to/...` 都应改成服务器实际路径。RGB 优先选 `export/images/`，COLMAP 模型优先检查 `export/sparse/0/`；若对应模型实际位于 `results/colmap/0/`，用该实际目录。`--colmap` 指向含 `cameras.bin`、`images.bin` 和模型其余文件的目录，而不是 `.bin` 文件本身。

```bash
python abot_custom_eval.py --repo . prepare \
  --rgb /path/to/scene/export/images \
  --depth /path/to/scene/export/depth \
  --colmap /path/to/scene/export/sparse/0 \
  --manifest /path/to/prepared/scene.json
```

该步骤不占 GPU，不修改源数据，不复制 4K 图像。它读取所有 TIFF 来统计有效像素，并保存实际绝对路径、视频分组、参考 c2w、相机参数、深度尺寸、缺失列表与输入帧号缺口。清单已存在时拒绝覆盖。

检查终端每条视频的 `rgb`、`poses`、`geometry_frames`、`rgb_gaps`。如果几何匹配帧数为零，脚本停止；若只是部分缺失，会完整记录。某个视频少于 3 个参考位姿或没有足够有效几何，则不能同时完成这里的全部指标。

## 3. 推理并评测

```bash
python abot_custom_eval.py --repo . evaluate \
  --manifest /path/to/prepared/scene.json \
  --checkpoint /path/to/checkpoint-XXXX/abot_recon_ema.safetensors \
  --backend flashinfer \
  --output /path/to/eval/model_A
```

`--checkpoint` 是权重文件，其同级必须保留匹配的 `compression.json`。删层数自动从元数据读取。若当前服务器的仓库原有评测使用 SDPA 回退，可将后端改成 `--backend sdpa`；比较实验应固定后端。

比较另一份同分支训练的 checkpoint 时，复用完全相同的 `scene.json`，换权重文件及空的输出目录。此脚本加载的是该仓库的完整微调导出；其他架构的预测需另做模型输出适配。

## 指标和输出

位姿：每条视频一次 Sim(3) 对齐，ATE RMSE、相邻帧平移 RPE RMSE、旋转 RPE RMSE。连续帧情况已与仓库 `pose_metrics()` 对比；有参考缺口时仅排除跨缺口 RPE 帧对，不重新对齐每段。

点云：使用模型直接输出的世界点图 `points`，以 `local_points[...,2]` 判断预测深度有效性。复用仓库 FOV 定义和最近邻重采样，将模型点图映射到原 TIFF 深度网格的可见区域。参考点由 COLMAP 相机反投影和 c2w 生成。整条视频一次 Umeyama Sim(3)，之后体素 `4/512`、刚性 ICP 阈值 `0.1`（最多 20 次），复用原点云评测函数。

```text
model_A/
├── protocol.json
├── summary.json
├── vid-实际日期-实际时间/
│   ├── camera_poses.npy
│   └── metrics.json
└── 其他视频序列/
```

每个 `metrics.json` 和最终 `summary.json` 包括：

| 字段 | 含义 | 趋势 |
|---|---|---|
| ate_m | 位置 ATE RMSE | 越低越好 |
| rpe_translation_m | 原始相邻帧平移 RPE RMSE | 越低越好 |
| rpe_rotation_deg | 原始相邻帧旋转 RPE RMSE，度 | 越低越好 |
| accuracy | 预测到参考点云的平均最近邻距离 | 越低越好 |
| completeness | 参考到预测点云的平均最近邻距离 | 越低越好 |
| chamfer | 上述两个距离的算术平均 | 越低越好 |
| f1_0.05 | 阈值 0.05 的 F1，0–100 | 越高越好 |
| f1_0.25 | 阈值 0.25 的 F1，0–100 | 越高越好 |

距离按当前约定使用米。宏平均按视频序列等权计算；不是将所有帧混在一起评分。如果你们原有基线把两个视频合并成一条轨迹，应先统一序列定义后比较。自建数据结果不等同于官方 7Scenes 基准结果。

评分会创建磁盘映射临时数组，约每个有效参考像素 25 字节。例如 1064×448×252 个有效像素约占 3.0 GB 临时磁盘；原生对齐/ICP还会使用额外 CPU 内存，规模可能为数 GB。成功后删除脚本创建的三份临时数组；失败时保留用于排查，使用新输出目录重跑。GPU 输入为逐帧加载，不将全部 4K RGB 预加载到显存。

## 本地验证及边界

```bash
python tests/test_abot_custom_eval.py --repo . -v
```

CPU 检查覆盖真实 COLMAP 二进制读写、相机位姿求逆、实际名称匹配及冲突、缺参考数据、视频分组、Z/range 反投影、FOV 裁剪/补边和无效预测、与仓库位姿指标的一致性，以及真实 Sim(3)+Open3D ICP 点云评分。

尚未取得服务器实际数据文件和模型权重，未运行该自建场景或 CUDA 推理。默认深度空间定义仍是全视野 Z 深度；单位按用户指定先取米。`poseInfo.txt` 中未定义的字段不影响本脚本，因为参考相机全部来自指定 COLMAP 模型。
