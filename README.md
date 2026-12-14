# 课程评价情感分类 | Course Review Sentiment Analysis

**[打开在线演示](https://liujunqi727-ctrl.github.io/course-review-sentiment/)**　·　[课堂扫码体验](examples/demo-qr.png)　·　[示例 CSV](examples/reviews.csv)

## 浏览器版 · 免安装

下载仓库并解压，双击 [index.html](index.html) 即可离线使用。支持单条评价、CSV 批量分析和结果下载；推理在浏览器内完成，无需 Python、服务器或 GPU。网页内嵌中文 MOOC 模型的特征哈希、IDF 与线性权重，不包含原始评价。若启用 GitHub Pages，请从 `main` 分支根目录发布。

中文模型采用字符 1–3 元组、TF-IDF 与 LinearSVC。原模型在 [MOOC 留出测试集](outputs/optimized_model_comparison.json)（1,406 条）上的准确率为 86.77%，Macro-F1 为 0.7624。中性标签由正负方面票数相等产生。模型可能把事实陈述判为负面，例如“课程共有八章，每周提交一次作业。”。浏览器版与原模型在 600 条合成评价和 3 条手写评价上的预测一致，这是实现一致性检查，不是额外的准确率测试。

## Python 版 · Streamlit 多任务实验

输入一条课程评价，或导入一份 CSV，查看正面、中性、负面预测、类别分布和逐条结果。界面使用 Streamlit，支持下载分析结果。

**默认中文演示可在 CPU 上运行。** 首次分析时，程序用 600 条模板合成评价在内存中训练 TF-IDF + 线性 SVM，无需下载预训练权重。它用于演示流程，不能用来衡量真实学生评价上的准确率。模型分数不是概率。

## 快速启动（Windows）

下载仓库并解压，进入能看到 `README.md` 的目录。在资源管理器地址栏输入 `powershell` 并回车。使用已安装的 Python 3.14（本项目测试版本），首次运行依次执行：

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_demo.bat
```

以后双击 `run_demo.bat` 即可。保留命令窗口，浏览器未自动打开时访问 [本机演示](http://127.0.0.1:8501)。按 Ctrl+C 停止服务。其他系统可在虚拟环境中安装相同依赖后运行 `python start_demo.py`。

## 试用方法

1. 保持默认任务“中文三分类 · 合成样本演示”，输入“老师讲解清晰，例子实用，收获很大。”，点击“分析评价”。
2. 批量分析时上传 [示例 CSV](examples/reviews.csv)，选择 `text` 列，点击“分析 CSV”。示例包含三条自编评价。也可使用自己的 CSV，每行一条、首行为列名，文件不超过 20 MB。
3. 查看类别分布，点击“下载分析结果 CSV”。切换分类任务可以浏览其他实验的评估报告。

## 真实数据实验

仓库保留 MOOC、iCourse、Coursera、高校课程反馈和 Udemy 等实验的代码及汇总指标。**这些任务的预测需要额外的本地权重**，缺少权重时仍可浏览报告。

例如，英文 Udemy 实验实际使用 6,507 条训练样本。固定测试集共 818 条，准确率 85.45%，Macro-F1 为 0.6006。标签由星级映射，类别不平衡，数据没有按课程独立划分。多轮实验复用了同一留出集，结果不代表在全新课程上的表现。续训和后续调参均保留了原模型。

- [中文模型比较](outputs/optimized_model_comparison.json) · [Udemy 续训记录](outputs/udemy_20261203_README.md) · [调参记录](outputs/udemy_20261211_optimization_README.md)
- [界面与模型加载](outputs/app.py) · [合成数据与基础模型](outputs/generate_and_train.py) · [Udemy 训练](outputs/train_udemy_feedback.py) · [调参](outputs/tune_udemy_feedback.py)

## 本地训练与模型恢复

演示无需重新训练。若要单独生成合成数据和模型，可在项目副本的虚拟环境中执行 `python outputs/generate_and_train.py`，会写入本地文件并更新 `outputs/training_results.json`。该报告只对应合成数据。

真实实验需要自行取得有权使用的数据、对应划分及前置模型，并按各脚本的输入路径放置。神经网络任务另需在虚拟环境内执行 `python -m pip install -r requirements-training.txt`。例如，恢复英文 Udemy 原模型时，将完整模型目录（含配置、分词器和权重）放到 `outputs/udemy_20261112_english_distilbert/`，重启后选择“英文三分类 · Udemy 课程评价”。

仓库不含真实评价原文、训练划分、大模型权重、运行日志或虚拟环境。实验记录中的相关路径指向本地文件，仅凭本仓库不能完整复现真实数据实验。
