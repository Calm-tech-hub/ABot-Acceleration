# main 与 11 数据集分支的分布式审计

审计日期：2026-11-12。main 基准：`3bdd61b122e63ccd9d071bd4d55248d1b73ccb72`；
修正前功能分支：`d893d571cb91916a4d4522e86231a53f7bb52e45`。
用户报告：同事的 main 双节点运行成功，功能分支单节点成功、多节点失败。
此前把截图中的旧文件名当作新任务未更新代码的证据不成立，不能据此否认 21807 的失败。

## 结论

分支确实增加了不属于数据接口改造的通信策略和初始化改动。这些改动未经目标集群验证，
具有引入多节点回归的可能；应先回到同事验证过的 main 行为，再在相同资源和环境下比较。
现有日志片段尚不能证明哪一个改动是 21807 的唯一根因。
`DeferredCudaCallError: device < num_gpus` 指向 CUDA 设备初始化，不能仅凭它认定 NCCL 网络根因；
单节点成功、多节点失败也可能与额外节点的设备、环境或启动差异有关。

## 已推送改动逐项核对

| 提交/位置 | main 行为 | 功能分支之前的行为 | 影响与处理 |
|---|---|---|---|
| `2990d9e`，训练 CLI | 正式训练在数据构建前导入模型/训练器、读取压缩方案，数据构建后初始化 Accelerator | 模型/训练器导入和压缩方案读取移至数据构建之后 | 改变 CUDA 探测出现的时机；恢复正式训练的 main 顺序，CPU 数据预检仍跳过模型导入 |
| `c03fec3`，`launch_node.sh` | `--rdzv_backend=c10d`，torchrun 默认超时 | 改为 `static`，额外写入 600 秒超时 | 改变 rendezvous 协议；恢复 c10d，超时默认 null，仅用户主动填写正整数时覆盖 join/read 超时 |
| `16a4032`，`train.sbatch` | 继承环境，NCCL 自行选择 | 多节点默认 `NCCL_IB_DISABLE=1`、`NCCL_DEBUG=INFO` | 改变传输方式和日志等级；已取消，batch 文件恢复与 main 一致 |
| `16a4032`，`launch_node.sh` | 不主动选择接口/IP 协议族 | 按到 peer 的 IPv4 路由写入 `NCCL_SOCKET_IFNAME`，默认 `AF_INET` | 可能选用不同于 main 自动发现的通信路径；已删除自动选择代码 |
| `d893d57`，训练 CLI | 不强制禁用 xformers；GPU 绑定交给原生 Accelerate | 强制 `XFORMERS_DISABLED=1`，在数据构建前手动枚举/绑定 GPU | 属于额外初始化改动，不能证明是根因；已撤回 |
| `submit_config.py` 和 YAML | 原交互脚本申请资源并继承环境 | 新增无交互提交和显式 NCCL 配置覆盖 | 保留用户要求的 YAML 功能；默认网络项全部 null，继承环境 |

初次 11 数据集改造没有修改原生 `_training_accelerator` 或其调用的 DDP 参数。
以分叉点 `12d1956` 比较，已推送分支的原生 `trainer.py`、checkpoint 保存逻辑、模型构造和
`src/abot_accel/__init__.py` 没有被这次数据接口改造改写。
main 在分叉后还增加了 checkpoint 错误报告和可选局部 KD；这些属于 main 的独立新增，
不能把分支未包含它们的 diff 解释成这次改造删除了 main 的功能。
当前 11 数据集模板仍关闭 KD，仅使用原生 GT 监督。

Slurm 仍为每节点一个 task、每 GPU 一个 torchrun worker，未重写 `CUDA_VISIBLE_DEVICES`。
数据改动集中在三个新增适配器、配置和 CPU 数据路由，不直接调用 CUDA 或 NCCL。
4 节点×8 GPU、每卡 batch 1、梯度累积 1 和用户指定的数据采样权重均保留。

## 未提交的 tmp 重构

用户要求参考 tmp 后，本地曾开始接入环境预检、相同 worker 的 rank 计算、
提前初始化的 DDP、独立通信探针及较长进程组超时。这批改动未提交、未推送，
因此不可能是此前服务器 21807 失败的原因。
本次收到 main 可用的证据后，已归档这批本地改动并从当前实现撤回。
此次修正采用 main 基准，不继续叠加这批尚未在服务器验证的改动。

## 个人 YAML 必须同步检查

新模板的以下字段全部为 null：

```yaml
cluster:
  rendezvous_timeout: null
  nccl_ib_disable: null
  nccl_debug: null
  nccl_socket_ifname: null
  nccl_socket_family: null
  gloo_socket_ifname: null
```

旧个人 YAML 中显式写入的 `1`、`INFO`、`AF_INET` 不会因为更新代码自动消失。
若要与 main 默认路径比较，需删除这些旧显式覆盖或改为 null；不要改动数据和权重路径。
null 继承提交环境，外部已有变量仍会生效，与 main 的继承行为一致。

先在和同事相同的两个节点、相同每节点卡数、同一 Python 环境和网络环境下复测，
再扩展到四节点。只比较双节点 main 和四节点功能分支不能隔离代码因素。
提交仍使用 `python cluster/submit_config.py --config-file /absolute/path/train.yaml`。
日志仍在 `logs/finetune16-任务编号.out`，训练产物仍存入个人 YAML 的 `output_dir`。

## 验证边界

本地检查真实 shell 启动器与冻结的 main 脚本在 1/2/4 节点下的 torchrun 参数、
GPU mask 和 NCCL 环境变量是否一致；只有 YAML 参数名称的兼容转换不同。
另检查原生 Accelerator 初始化顺序、显式配置覆盖、11 数据集路由、CPU 数据预检和压缩梯度。
本机无目标集群 GPU，未执行实际双节点/四节点 NCCL 训练，不把本地测试通过写成服务器故障已解决。
