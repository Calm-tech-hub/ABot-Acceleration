# 环境

本机复用 `/root/autodl-tmp/env/abot-recon`，没有重新安装、升级或更改该环境。

本次验证的主要版本：

```text
Python 3.10
torch 2.7.1+cu128
torchvision 0.22.1+cu128
flashinfer-python 0.7.2.post1
flashinfer-cubin 0.7.2.post1
triton 3.3.1
numpy 1.26.1
scipy 1.15.3
safetensors 0.8.0
einops 0.8.2
matplotlib 3.10.9
tqdm 4.70.1
Pillow 12.3.0
ninja 1.13.2
```

还需要原生模型使用的 `omegaconf`、兼容的 NVIDIA 驱动、CUDA 编译工具链及 CUDA 开发头文件。版本表用于记录本机验证环境，不是要求直接覆盖另一机器现有环境的安装命令。

启动器读取 `scripts/local_env.sh` 设置 Python、CUDA_HOME、库目录和编译架构。这一文件包含本机路径并被 gitignore 排除。它不覆盖 `CUDA_VISIBLE_DEVICES`，因此集群分配的可见 GPU 仍然生效。

源码中含完整原生 cuRoPE 扩展；本机已放入可用的 Python 3.10 编译文件。换 Python / PyTorch / CUDA 环境后，在相应环境执行：

```bash
bash scripts/build_curope.sh
```

工程优化使用的 current-stream 扩展由 PyTorch 在首次加载时编译到扩展缓存。FlashInfer 也可能首次 JIT 编译。重新部署后首次启动慢不能当作稳态推理性能。

推荐直接使用 `run.py` 或 `scripts/run.sh`。`pyproject.toml` 仅支持此完整目录上的 editable 开发安装；它不将大权重和第三方源码打进独立 wheel，因此不要只复制一个 wheel 期待模型可运行。
