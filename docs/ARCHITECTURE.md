# 代码职责与解耦

## 调用关系

```text
run.py → cli.py → model.load_model()
                    ├── CompressionPlan：读固定配置与权重
                    ├── ReleasedABotReconModel：严格加载原版 checkpoint
                    ├── CompressedABot：跳过指定 block，执行区间边界补偿
                    └── backend=optimized 时才调用 engineering.enable()
                 → inference.run_paths() → 保存轨迹 / 点云 / 俯视图
```

`compression` 不导入 `engineering`。切换执行后端不会换删层位置、补偿矩阵或输入预处理。工程优化需要知道哪些 block 已删除，以避免为它们分配权重和 KV，但不负责决定删哪些层。

## 删层与补偿

- `compression/plan.py`：读取五份 JSON 配置及 safetensors 补偿权重。
- `compression/network.py`：显式的 paged decoder 子类。跳过整个被删除 block，在每个删除区间末端对特征应用补偿。
- `BoundaryMap`：前 5 个特殊 token 和余下 patch token 分别做 FP32 矩阵乘法，再恢复激活 dtype。
- 原始层号保持不变。删除全局注意力 block 后仍推进其逻辑编号，避免剩余层错用 KV。
- 保留前两层与最后两层，保持初始 KV planner 及输出头需要的两层特征接口。

补偿文件是已有独立校准阶段的冻结结果。`weights/intervals` 保存原始拟合文件及元数据，`weights/pruned_*` 是实际推理所需的精简导出。此目录整理的是已确定方案的推理实现，不包含曾经运行过的候选搜索、实验调度器和失败方案。

## 工程优化

| 文件 | 职责 |
|---|---|
| `runtime.py` | 只在当前模型实例上装配优化，按冻结的 dtype 清单调整参数存储 |
| `kv_cache.py` | 只为保留的全局层分配 KV；回收页数由窗口长度决定 |
| `parallel_heads.py` | 点、置信度、相机三个 decoder 使用独立 CUDA stream，汇合后再输出 |
| `graph.py` | 启动帧沿用普通执行，稳态帧使用 CUDA Graph；保留逐帧位置、KV 页表与相机状态更新 |
| `rope_layout.py` | 合并旋转位置编码与张量布局处理 |
| `curope.py`、`csrc/` | RoPE2D 的 current-stream CUDA 实现，支持多 stream 与 Graph |
| `dtype_b16.json` | 删 16 层方案已验证的 BF16 参数存储清单；补偿矩阵仍是 FP32 |

未加入量化、输出头跳过、输入预取流水线和额外工作区缩减。优化后端当前只开放删 16 层配置，其他档位不能仅改一个数字就视为已验证。

## 原生 ABot 的扩展接口

`third_party/abot` 是本地原生实现快照，保留许可证。仅加入三个通用扩展位置：

1. 包装器允许注入 `network_class`，用于构建 `CompressedABot`。
2. network 允许注入 `paged_manager_factory`，并将三个 decoder 调用提取成 `_decode_prediction_features()`。
3. paged attention 可通过实例的 `rotary_impl` 指定旋转位置编码实现。

默认行为仍使用原实现。没有运行时 AST 改写、`exec` 注入或进程全局类方法替换。CUDA Graph 的接管和 stream 调度均局限于当前模型实例；同一实例一次只处理一条序列。

原始文件校验和在 `third_party/SOURCE.json`。当前机器编译的 `.so` 不属于可跨平台复用的源码，换环境需要重新编译。
