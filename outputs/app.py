import hashlib
import io
import json
import re
import unicodedata
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


OUT = Path(__file__).resolve().parent
METRICS_PATH = OUT / "optimized_model_comparison.json"
MAX_LENGTH = 96
THREE_CLASS = {
    "title": "三分类 · MOOC",
    "labels": ["负面", "中性", "正面"],
    "svm_key": "mooc_three_class_tfidf_svm",
    "bert_key": "mooc_three_class_chinese_roberta",
    "svm_file": "optimized_mooc_tfidf_svm.joblib",
    "bert_dir": "optimized_mooc_chinese_roberta",
    "test_key": "test",
    "note": "中性标签由方面情感正负票数相同生成，尚未经过人工逐条确认。",
}
BINARY_CLASS = {
    "kind": "icourse",
    "title": "二分类 · iCourse",
    "labels": ["负面", "正面"],
    "svm_key": "icourse_binary_tfidf_svm",
    "bert_key": "icourse_binary_chinese_roberta",
    "svm_file": "optimized_icourse_tfidf_svm.joblib",
    "bert_dir": "optimized_icourse_chinese_roberta",
    "test_key": "external_test",
    "note": "数据集文件与 README 中的人工/半监督来源说明存在矛盾，指标仍属暂定。",
}
THREE_CLASS["kind"] = "mooc"
COURSERA_CLASS = {
    "kind": "coursera",
    "title": "英文三分类 · Coursera",
    "labels": ["负面", "中性", "正面"],
    "svm_key": "coursera_english_tfidf_svm",
    "bert_key": "coursera_english_distilbert",
    "svm_file": "coursera_english_tfidf_svm.joblib",
    "bert_dir": "coursera_english_distilbert",
    "max_length": 128,
    "note": "数据仓库未注明许可或原始采集与标注方法；结果仅作本地探索性实验。",
}
STUDENT_FEEDBACK_CLASS = {
    "kind": "student_feedback",
    "title": "英文三分类 · 高校课程反馈",
    "labels": ["负面", "中性", "正面"],
    "metric_labels": ["negative", "neutral", "positive"],
    "bert_key": "student_feedback_distilbert",
    "bert_dir": "student_feedback_english_distilbert",
    "max_length": 128,
    "note": "训练集去重后仅 638 条；测试集 96 条，结果仅作小样本探索性参考。",
}
UDEMY_CLASS = {
    "kind": "student_feedback",
    "title": "英文三分类 · Udemy 课程评价",
    "labels": ["负面", "中性", "正面"],
    "metric_labels": ["negative", "neutral", "positive"],
    "bert_dir": "udemy_20261112_english_distilbert",
    "metrics_file": "udemy_20261112_training_results.json",
    "max_length": 256,
    "note": "情感标签来自星级映射：0.5–2 星负面，2.5–3.5 星中性，4–5 星正面；评分与文本情感可能不一致。",
}
UDEMY_CONTINUED_CLASS = {
    **UDEMY_CLASS,
    "title": "英文三分类 · Udemy 续训结果（2026-12-03）",
    "bert_dir": "udemy_20261203_english_distilbert",
    "metrics_file": "udemy_20261203_training_results.json",
}


st.set_page_config(
    page_title="课程评价情感分析",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    :root {
        --ink: #202b27;
        --muted: #68756f;
        --line: #e2e9e5;
        --surface: #ffffff;
        --page: #f5f8f6;
        --green: #167b64;
    }
    [data-testid="stAppViewContainer"] { background: var(--page); color: var(--ink); }
    [data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--line); }
    .block-container { max-width: 1220px; padding-top: 1.55rem; padding-bottom: 3rem; }
    h1 { font-size: 1.85rem !important; line-height: 1.25 !important; color: var(--ink); }
    h2, h3 { color: var(--ink); }
    p, label, [data-testid="stCaptionContainer"] { color: var(--muted); }
    [data-testid="stMetric"] {
        background: var(--surface); border: 1px solid var(--line);
        border-radius: 6px; padding: 0.8rem 1rem;
    }
    [data-testid="stMetricValue"] { color: var(--ink); }
    .stButton > button, .stDownloadButton > button {
        min-height: 2.55rem; border-radius: 5px; font-weight: 600;
    }
    .stButton > button[kind="primary"] { background: var(--green); border-color: var(--green); }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 5px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_expanded_metrics():
    path = OUT / "expanded_mooc_training_results.json"
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_coursera_metrics():
    path = OUT / "coursera_training_results.json"
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_student_feedback_metrics(filename="student_feedback_training_results.json"):
    path = OUT / filename
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="正在载入 SVM 模型…")
def load_svm(path_string):
    return joblib.load(path_string)


@st.cache_resource(show_spinner="正在载入 RBT3 模型…")
def load_bert(path_string, device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path_string, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path_string, local_files_only=True
    ).to(device)
    model.eval()
    return tokenizer, model


def anonymize(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"https?://\S+|www\.\S+", "网址", text, flags=re.I)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "邮箱", text)
    text = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "电话", text)
    text = re.sub(r"(?<!\d)(?:\+?\d[\d ().-]{7,}\d)(?!\d)", "PHONE", text)
    text = re.sub(r"(?<!\d)\d{15,18}(?!\d)", "证件号", text)
    text = re.sub(r"[\u4e00-\u9fff]{1,3}(?:老师|教授)", "教师", text)
    return re.sub(r"\s+", " ", text).strip()


def predict_svm(model, texts):
    import numpy as np

    predictions = model.predict(texts)
    raw_scores = model.decision_function(texts)
    classes = list(model.classes_)
    if raw_scores.ndim == 1:
        score_matrix = np.column_stack((-raw_scores, raw_scores))
    else:
        score_matrix = raw_scores
    predicted_indices = [classes.index(label) for label in predictions]
    top_scores = [score_matrix[row, index] for row, index in enumerate(predicted_indices)]
    details = pd.DataFrame(score_matrix, columns=classes)
    return list(predictions), top_scores, details, "SVM 判别分数（非概率）"


def predict_bert(path_string, device, texts, max_length=MAX_LENGTH):
    import torch

    tokenizer, model = load_bert(path_string, device)
    labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    all_scores = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            batch = tokenizer(
                texts[start : start + 32],
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            all_scores.extend(torch.softmax(logits, dim=1).cpu().tolist())
    score_frame = pd.DataFrame(all_scores, columns=labels)
    indices = score_frame.to_numpy().argmax(axis=1)
    predictions = [labels[index] for index in indices]
    top_scores = [all_scores[row][index] for row, index in enumerate(indices)]
    return predictions, top_scores, score_frame, "Softmax 分数（未经概率校准）"


def predict_texts(task, model_kind, device, texts):
    clean_texts = [anonymize(text) for text in texts]
    if task["kind"] == "demo":
        return predict_svm(demo_svm(), clean_texts)
    expanded = "扩展" in model_kind
    if "SVM" in model_kind:
        model_name = "expanded_mooc_tfidf_svm.joblib" if expanded else task["svm_file"]
        model_path = OUT / model_name
        model = load_svm(str(model_path))
        return predict_svm(model, clean_texts)
    model_dir = "expanded_mooc_chinese_roberta" if expanded else task["bert_dir"]
    model_path = str(OUT / model_dir)
    return predict_bert(model_path, device, clean_texts, task.get("max_length", MAX_LENGTH))


def read_uploaded_csv(data):
    try:
        return pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(data), encoding="gb18030")


def build_batch_output(frame, positions, predictions, scores):
    output = frame.copy()
    output["预测情感"] = "未输入"
    output["模型分数"] = pd.Series(float("nan"), index=output.index, dtype="float64")
    for position, prediction, score in zip(positions, predictions, scores, strict=True):
        row_label = output.index[position]
        output.at[row_label, "预测情感"] = prediction
        output.at[row_label, "模型分数"] = round(float(score), 4)
    return output


def render_score_chart(details):
    chart = details.iloc[0].rename_axis("情感类别").to_frame("模型分数")
    st.bar_chart(chart, horizontal=True, height=175, color="#167b64")


def render_model_report(task, metrics, model_kind):
    if task["kind"] == "demo":
        st.info("演示使用 600 条合成样本即时训练字符 TF-IDF + LinearSVC。模板样本不能代表实际准确率。选择其他任务可查看对应的历史实验报告。")
        return
    experiments = metrics["experiments"]
    if task["kind"] == "student_feedback":
        student_metrics = load_student_feedback_metrics(
            task.get("metrics_file", "student_feedback_training_results.json")
        )
        reports = {
            "English DistilBERT": student_metrics["test"],
            "微调前 DistilBERT": student_metrics["baseline_test"],
        }
        st.caption(f"固定留出测试集 {student_metrics['test']['rows']:,} 条；请结合各类别 F1 判断表现。")
        if task.get("metrics_file"):
            st.caption("相似评价按组划分，未按课程独立划分；历史训练样本参与本轮训练。")
            if student_metrics.get("output_run"):
                st.caption("续训沿用原有数据划分，测试指标用于回归比较，不代表新增独立测试结果。")
                if student_metrics.get("best_epoch") == 0:
                    st.info("本次续训未超过原模型的验证集表现，当前载入的是保留的原模型权重。")
            retention = student_metrics.get("historical_tests", {})
            if retention:
                names = {"uom": "UOM 学生反馈", "student_feedback": "高校课程反馈"}
                with st.expander("历史测试集表现"):
                    st.dataframe(pd.DataFrame([
                        {"测试集": names.get(name, name),
                         "样本数": item["after"]["rows"],
                         "本轮训练前 Macro F1": item["baseline"]["macro_f1"],
                         "本轮训练后 Macro F1": item["after"]["macro_f1"]}
                        for name, item in retention.items()
                    ]), hide_index=True, width="stretch")
        st.warning(task["note"] + " 数据仓库未声明数据许可，原始评论仅保留本地。")
    elif task["kind"] == "coursera":
        coursera_metrics = load_coursera_metrics()
        coursera_experiments = coursera_metrics["experiments"]
        reports = {
            "TF-IDF SVM": coursera_experiments[task["svm_key"]]["test"],
            "English DistilBERT": coursera_experiments[task["bert_key"]]["test"],
        }
        st.caption("模型使用独立的英文课程评价数据训练和测试。")
        st.warning(task["note"])
    elif task["kind"] == "mooc":
        expanded_metrics = load_expanded_metrics()
        dataset_choice = st.selectbox(
            "评估数据",
            ["旧 MOOC 测试集", "新增星级评价测试集"],
            key="report_dataset",
        )
        expanded_experiments = expanded_metrics["experiments"]
        if dataset_choice == "新增星级评价测试集":
            comparison = expanded_metrics["baseline_comparison"]["new_source_test"]
            reports = {
                "TF-IDF SVM": comparison["optimized_tfidf_svm"],
                "中文 RBT3": comparison["optimized_chinese_roberta"],
                "扩展版 TF-IDF SVM": expanded_experiments["expanded_tfidf_svm"]["new_source_test"],
                "扩展版 RBT3": expanded_experiments["expanded_chinese_roberta"]["new_source_test"],
            }
            st.caption("新来源标签由 1–5 星评分映射；该测试集类别分布不均衡。")
        else:
            reports = {
                "TF-IDF SVM": experiments[THREE_CLASS["svm_key"]]["test"],
                "中文 RBT3": experiments[THREE_CLASS["bert_key"]]["test"],
                "扩展版 TF-IDF SVM": expanded_experiments["expanded_tfidf_svm"]["legacy_mooc_test"],
                "扩展版 RBT3": expanded_experiments["expanded_chinese_roberta"]["legacy_mooc_test"],
            }
            st.caption("旧测试集标签由方面情感票数生成，与星级评价测试集的标签来源不同。")
        st.warning(
            "新增语料含约 40,906 条原始评价（清理去重后 22,024 条）；来源仓库没有单独的数据许可文件，原始数据仅保留本地。"
        )
        if dataset_choice == "旧 MOOC 测试集":
            st.warning(task["note"])
        else:
            st.warning("新增语料类别明显不均衡，负面和中性评分样本较少；请同时查看各类别 F1。")
    else:
        reports = {
            "TF-IDF SVM": experiments[task["svm_key"]][task["test_key"]],
            "中文 RBT3": experiments[task["bert_key"]]["test"],
        }
        st.warning(task["note"])

    rows = [
        {
            "模型": name,
            "测试样本": result["rows"],
            "准确率": f"{result['accuracy']:.1%}",
            "Macro F1": f"{result['macro_f1']:.1%}",
        }
        for name, result in reports.items()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("#### 各类别 F1")
    per_class = pd.DataFrame(
        {
            name: [
                result["classification_report"][label]["f1-score"]
                for label in task.get("metric_labels", task["labels"])
            ]
            for name, result in reports.items()
        },
        index=task["labels"],
    )
    per_class.index.name = "情感类别"
    st.bar_chart(per_class, horizontal=True, height=260)

    selected = reports.get(model_kind, reports.get("中文 RBT3"))
    st.markdown("#### 当前模型混淆矩阵")
    matrix = pd.DataFrame(
        selected["confusion_matrix"],
        index=pd.Index(task["labels"], name="真实类别"),
        columns=pd.Index(task["labels"], name="预测类别"),
    )
    st.dataframe(matrix, width="stretch")
    st.caption("测试集结果来自本地固定划分；模型分数仅用于实验参考。")


st.sidebar.markdown("### 分析设置")
DEMO = dict(title="中文三分类 · 合成样本演示", kind="demo", labels=THREE_CLASS["labels"])

@st.cache_resource
def demo_svm():
    from generate_and_train import make_model, make_synthetic_reviews
    rows = make_synthetic_reviews()
    return make_model(0.1).fit(rows["text"], rows["label"])


tasks = {
    item["title"]: item
    for item in (DEMO, STUDENT_FEEDBACK_CLASS, UDEMY_CONTINUED_CLASS, UDEMY_CLASS, THREE_CLASS, BINARY_CLASS, COURSERA_CLASS)
}
task_name = st.sidebar.selectbox("分类任务", list(tasks))
task = tasks[task_name]
if task["kind"] == "demo":
    model_options = ["TF-IDF SVM"]
elif task["kind"] == "student_feedback":
    model_options = ["English DistilBERT"]
elif task["kind"] == "coursera":
    model_options = ["TF-IDF SVM", "English DistilBERT"]
else:
    model_options = ["TF-IDF SVM", "中文 RBT3"]
if task["kind"] == "mooc":
    model_options += ["扩展版 TF-IDF SVM", "扩展版 RBT3"]
model_kind = st.sidebar.selectbox(
    "模型",
    model_options,
    index=0 if len(model_options) == 1 else 1,
    key="model_kind",
)

ready = True
if task["kind"] == "demo":
    st.info("中文演示使用合成样本，仅供体验。可上传 examples/reviews.csv 试用批量分析。")
else:
    if "SVM" in model_kind:
        required = OUT / ("expanded_mooc_tfidf_svm.joblib" if "扩展" in model_kind else task["svm_file"])
    else:
        required = OUT / ("expanded_mooc_chinese_roberta" if "扩展" in model_kind else task["bert_dir"]) / "model.safetensors"
    ready = required.is_file()
    if not ready:
        st.warning(f"历史报告可查看。预测需要 outputs/{required.relative_to(OUT).as_posix()}，请先放入完整模型或切换至合成样本演示。")
device = "cpu"
device_display = "CPU"
cuda_available = False
if ready and "SVM" not in model_kind:
    try:
        import torch
        import transformers
    except ImportError:
        st.warning("请先安装 requirements-training.txt。")
        st.stop()

    cuda_available = torch.cuda.is_available()
    device_options = ["自动"] + (["GPU"] if cuda_available else []) + ["CPU"]
    device_choice = st.sidebar.selectbox("计算设备", device_options, index=0)
    if device_choice == "GPU":
        device = "cuda"
        device_display = torch.cuda.get_device_name(0)
    elif device_choice == "自动" and cuda_available:
        device = "cuda"
        device_display = torch.cuda.get_device_name(0)
    else:
        device_display = "CPU"
    if not cuda_available:
        st.sidebar.caption("当前环境未检测到 CUDA，将使用 CPU。")
elif ready:
    st.sidebar.caption("SVM 使用 CPU。")
    device_display = "CPU"

st.sidebar.divider()
st.sidebar.caption("模型在本机运行；上传的 CSV 不会发送到外部服务。")

st.title("课程评价情感分析")
st.caption(f"{task['title']} · {model_kind} · {device_display}")

single_tab, batch_tab, report_tab = st.tabs(["单条分析", "批量分析", "模型表现"])

with single_tab:
    review = st.text_area("课程评价", height=150, max_chars=5000, key="single_review")
    if st.button("分析评价", type="primary", disabled=not ready or not review.strip(), key="analyze_single"):
        try:
            with st.spinner("正在分析…"):
                predictions, scores, details, score_description = predict_texts(
                    task, model_kind, device, [review]
                )
            left, right = st.columns([1, 2], vertical_alignment="center")
            left.metric("预测情感", predictions[0])
            right.metric("模型分数", f"{scores[0]:.3f}")
            st.caption(score_description)
            st.markdown("#### 各类别分数")
            render_score_chart(details)
        except Exception as exc:
            st.error(f"模型分析失败：{exc}")

with batch_tab:
    uploaded = st.file_uploader("评价 CSV", type=["csv"], key="review_csv")
    if uploaded is not None:
        raw = uploaded.getvalue()
        if len(raw) > 20 * 1024 * 1024:
            st.error("文件超过 20 MB，请拆分后再分析。")
        else:
            try:
                frame = read_uploaded_csv(raw)
                if frame.empty or len(frame.columns) == 0:
                    st.warning("CSV 中没有可分析的记录。")
                else:
                    likely_text_columns = ["text", "评价", "评论", "内容", "review", "course_review"]
                    default_column = next(
                        (column for column in frame.columns if str(column).lower() in likely_text_columns),
                        frame.columns[0],
                    )
                    text_column = st.selectbox(
                        "评价文本列", list(frame.columns), index=list(frame.columns).index(default_column)
                    )
                    st.dataframe(frame.head(6), hide_index=True, width="stretch")
                    signature = hashlib.sha1(raw).hexdigest()
                    signature = (signature, text_column, task_name, model_kind, device)
                    if st.button("分析 CSV", type="primary", disabled=not ready, key="analyze_batch"):
                        texts = frame[text_column].fillna("").astype(str).tolist()
                        nonempty = [index for index, text in enumerate(texts) if text.strip()]
                        if not nonempty:
                            st.warning("所选列没有非空评价。")
                        else:
                            with st.spinner(f"正在分析 {len(nonempty):,} 条评价…"):
                                predictions, scores, _, score_description = predict_texts(
                                    task, model_kind, device, [texts[index] for index in nonempty]
                                )
                            output = build_batch_output(frame, nonempty, predictions, scores)
                            st.session_state["batch_signature"] = signature
                            st.session_state["batch_output"] = output
                            st.session_state["batch_score_description"] = score_description
                    if st.session_state.get("batch_signature") == signature:
                        output = st.session_state["batch_output"]
                        counts = output["预测情感"].value_counts().reindex(task["labels"], fill_value=0)
                        metric_columns = st.columns(len(task["labels"]))
                        for column, label in zip(metric_columns, task["labels"]):
                            column.metric(label, f"{int(counts[label]):,}")
                        st.caption(st.session_state.get("batch_score_description", ""))
                        st.bar_chart(counts.rename_axis("情感类别"), horizontal=True, color="#167b64")
                        st.dataframe(output, hide_index=True, width="stretch")
                        st.download_button(
                            "下载分析结果 CSV",
                            data=output.to_csv(index=False).encode("utf-8-sig"),
                            file_name="course_sentiment_results.csv",
                            mime="text/csv",
                            key="download_batch",
                        )
            except Exception as exc:
                st.error(f"CSV 读取或分析失败：{exc}")

with report_tab:
    if METRICS_PATH.exists():
        try:
            render_model_report(task, load_metrics(), model_kind)
        except Exception as exc:
            st.error(f"无法读取模型评估结果：{exc}")
    else:
        st.info("尚未找到模型评估结果文件。")
