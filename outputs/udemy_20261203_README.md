# 2026-12-03 Udemy 续训记录

从 `udemy_20261112_english_distilbert` 权重继续训练，重新初始化 AdamW 优化器。沿用桌面上传包 `training_data_local_only/udemy_20261112/` 的固定数据划分，并校验 SHA256；本次没有新增数据或重新划分。

实际训练数据 6,507 条（Udemy 训练样本 4,091 条 + 历史训练样本 2,416 条）；验证集 819 条，测试集 818 条。GPU 为 RTX 5070 Laptop，bfloat16，batch size 16，max length 256，学习率 2e-6，最多 5 轮，patience 2。

| 候选权重 | 验证集 Macro-F1 | 平均训练损失 |
| --- | ---: | ---: |
| 训练前 | 0.644154 | — |
| 续训第 1 轮 | 0.635558 | 0.234128 |
| 续训第 2 轮 | 0.641385 | 0.210699 |

连续两轮没有超越原模型，提前停止。仅依据验证集选择，最终保留训练前权重（best_epoch=0）；新输出目录是本次实验选中的模型，预测参数与原模型相同，不能视为性能提升。

选定模型后才计算测试指标：Udemy 测试集准确率 85.45%，Macro-F1 0.600581；UOM 历史测试集 Macro-F1 0.799763，高校课程反馈历史测试集 0.799522，均与训练前一致。重复使用的留出集用于回归比较，不是新的独立泛化评估。Udemy 标签来自星级映射；类别不均衡，且未按课程独立划分。

- 模型：`outputs/udemy_20261203_english_distilbert/`
- 完整报告：`outputs/udemy_20261203_training_results.json`
- 运行日志：`outputs/udemy_20261203_training.log`
- 网页任务：`英文三分类 · Udemy 续训结果（2026-12-03）`，明确提示保留原权重。

在桌面上传包根目录复现时，需要使用新的输出名，避免覆盖现有结果：

```powershell
py -X utf8 outputs/train_udemy_feedback.py --base-model outputs/udemy_20261112_english_distilbert --output-run udemy_20261203_reproduce --run-date 2026-12-03 --epochs 5 --patience 2 --learning-rate 2e-6
```

沿用 seed 20261112；不同运行环境与 GPU 非确定性可能造成数值差异。此次为模型权重续训，未恢复上轮优化器或随机数状态。
