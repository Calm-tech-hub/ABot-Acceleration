#!/usr/bin/env bash
# 使用 source 加载；只影响当前进程及子进程，不修改 conda 环境。
# 如果算子测试最终使用的是另一套 12.4 Toolkit，请同步修改下一行。
export CUDA_HOME=/starmap/nas/miniconda3/envs/layerpano121
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=4
export PYTHONPATH="/starmap/nas/workspace/xwx1555005/flashinfer-025${PYTHONPATH:+:$PYTHONPATH}"
# 支持 conda 的两种 Toolkit 布局；不把别人的整个环境加入 LD_LIBRARY_PATH。
for fi_inc in "$CUDA_HOME/include" "$CUDA_HOME/targets/x86_64-linux/include"; do
    if [[ -f "$fi_inc/cuda_runtime.h" ]]; then
        export CPATH="$fi_inc${CPATH:+:$CPATH}"
        break
    fi
done
for fi_lib in "$CUDA_HOME/lib64" "$CUDA_HOME/lib" "$CUDA_HOME/targets/x86_64-linux/lib"; do
    if [[ -f "$fi_lib/libcudart.so" ]]; then
        export LIBRARY_PATH="$fi_lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
        break
    fi
done
unset fi_inc fi_lib
