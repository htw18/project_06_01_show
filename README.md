# 单样本数据集元学习原型
# Meta-learning with Single-Sample Datasets (Prototype)

**项目简介**：探索一种元学习训练算法，训练的每一步为一次单步的元学习，不考虑负样本时元学习的两个数据集分别只有一条数据，因此命名为**单样本数据集元学习**。训练目标函数为两条相关数据在常规目标函数上的梯度向量的余弦，负样本使用无关数据。算法用梯度差分近似二阶项，为此实现了专门的优化器 `Project06Task01Optimizer` 和流水线并行方法。训练直接目标为提升模型从一条数据的学习中提升在相关任务上的表现的能力，理论目标为提升模型的**关联学习能力**（详见技术报告）。

**技术报告**：此项目的详细信息见技术报告 `report.pdf`。

**项目状态**：端到端训练（非流水线版和流水线版）流程已跑通，目标函数未能稳步提升，评测指标无明显提升，未能证明训练方法有效性。截至项目结束，失败原因未能定位，训练方法仍在调整。

**条件**：原实验使用模型为 Phi-3-mini-128k-instruct (3.8B)；使用设备为 8×A800（非流水线版为 4×A800）；使用数据为 humaneval 开源数据集和我自己从 codeforces 上爬取的数据。

## 仓库结构

| 路径 | 说明 |
|---|---|
| `phi3/` | 基于 Phi-3 架构修改的模型定义；非流水线版使用 `modeling_phi3_model_parallel.py`，流水线版使用 `modeling_phi3_pipeline_parallel.py` |
| `optimizer_project06task01.py` | 基于 AdamW 修改的元学习优化器 |
| `train.py` | 非流水线版训练脚本 |
| `train_pipeline.py` | 子任务级流水线调度版训练脚本 |
| `script/run.sh` | 训练命令示例 |
| `util/pipeline.py` | 流水线调度辅助 |
| `util/dataset.py` | 数据加载 |
| `util/calculate_loss.py` | 常规损失函数计算 |
| `eval_cosine.py` | 梯度余弦计算与训练有效性初步评估（比较相关数据的梯度余弦相比无关数据是否提升） |
| `generate.py` | 评测脚本（部分） |

## 环境、运行、数据

环境配置记录遗失，以下是大致依赖，未经实测：

```text
torch
transformers
```

`script/run.sh` 展示了训练命令的样例，包含非流水线版本和流水线版本，也展示了评测过程中的“生成回答”步骤。训练数据集的处理和剩余评测过程不在展示范围内。训练使用的数据集来自网站 codeforces，我独立爬取、处理。评测使用 humaneval。

## 已知问题

**GPU 间通信**：使用 `Tensor.copy_()`，未使用 NCCL P2P 传输，未做通信计算重叠，这是当前首要性能瓶颈。

**内积计算**：优化器的 `param_operate_dot()` 的内积操作由 `float(torch.mul(...).sum())` 实现，性能与精度都较粗糙。

**流水线调度的 GPU 同步**：流水线调度的正常运行依赖子任务内部过程的正确性，没有使用显式的 `torch.cuda.synchronize()` 等标准方法，不够稳妥。

## 许可证

本仓库以 MIT 许可证发布。